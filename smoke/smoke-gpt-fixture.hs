-- | Deterministic GPT fixture oracle.
--
-- Uses only the fixed weights/inputs in "GptFixture" (no /tmp files, no
-- random initialisation), checks exact golden forward/loss values and the
-- backward gradient shapes/finiteness, and exits non-zero on any failure.
module Main (main) where

import Circuit.LLM.Backprop
  ( BlockGrads (..),
    GptGrads (..),
    crossEntropyBwd,
    gptBackward,
  )
import Circuit.LLM.GPT (forward)
import GptFixture
  ( goldenLogits,
    goldenLoss,
    tinyConfig,
    tinyInputIds,
    tinyModel,
    tinyTargetIds,
  )
import Numeric.LinearAlgebra
  ( Matrix,
    Vector,
    cols,
    norm_2,
    rows,
    sumElements,
    toList,
  )
import Numeric.LinearAlgebra qualified as LA
import System.Exit (exitFailure)

relClose :: Double -> Double -> Double -> Bool
relClose tol a b = abs (a - b) <= tol * max 1 (max (abs a) (abs b))

matrixClose :: Double -> Matrix Double -> Matrix Double -> Bool
matrixClose tol a b =
  rows a == rows b
    && cols a == cols b
    && and (zipWith (relClose tol) (toList (LA.flatten a)) (toList (LA.flatten b)))

finiteList :: [Double] -> Bool
finiteList = all (\x -> not (isNaN x) && not (isInfinite x))

finiteMatrix :: Matrix Double -> Bool
finiteMatrix = finiteList . toList . LA.flatten

finiteVector :: Vector Double -> Bool
finiteVector = finiteList . toList

main :: IO ()
main = do
  let cfg = tinyConfig
      model = tinyModel
      inputIds = tinyInputIds
      targetIds = tinyTargetIds
      logits = forward cfg model inputIds
      logitsAgain = forward cfg model inputIds
      finiteLogits = finiteMatrix logits
      shapeOk = LA.size logits == (3, 4)
      deterministic = logits == logitsAgain
      goldenOk = matrixClose 1e-9 logits goldenLogits
      (ceLoss, ceGrad) = crossEntropyBwd logits targetIds
      ceGoldenOk = relClose 1e-9 ceLoss goldenLoss
      ceGradFinite = finiteMatrix ceGrad
      ceGradZeroSum = relClose 1e-10 (sumElements ceGrad) 0
      (loss, grads) = gptBackward cfg model inputIds targetIds
      lossFinite = not (isNaN loss) && not (isInfinite loss)
      lossMatchesCe = relClose 1e-9 loss ceLoss
      lossGoldenOk = relClose 1e-9 loss goldenLoss
      blocksOk = length (ggBlocks grads) == 1
      gradShapesOk =
        LA.size (ggWte grads) == (4, 2)
          && LA.size (ggWpe grads) == (1024, 2)
          && LA.size (ggHead grads) == (2, 4)
          && length (toList (ggHeadB grads)) == 4
          && length (toList (ggLnGamma grads)) == 2
          && length (toList (ggLnBeta grads)) == 2
      blockShapesOk = case ggBlocks grads of
        [b] ->
          LA.size (bgAttnWq b) == (2, 2)
            && LA.size (bgAttnWk b) == (2, 2)
            && LA.size (bgAttnWv b) == (2, 2)
            && LA.size (bgAttnWo b) == (2, 2)
            && LA.size (bgFfnW1 b) == (2, 8)
            && LA.size (bgFfnW2 b) == (8, 2)
            && length (toList (bgFfnB1 b)) == 8
            && length (toList (bgFfnB2 b)) == 2
        _ -> False
      gradsFinite =
        finiteMatrix (ggWte grads)
          && finiteMatrix (ggWpe grads)
          && finiteVector (ggHeadB grads)
          && finiteMatrix (ggHead grads)
          && finiteVector (ggLnGamma grads)
          && finiteVector (ggLnBeta grads)
          && all blockFinite (ggBlocks grads)
      blockFinite b =
        finiteMatrix (bgAttnWq b)
          && finiteMatrix (bgAttnWk b)
          && finiteMatrix (bgAttnWv b)
          && finiteMatrix (bgAttnWo b)
          && finiteMatrix (bgFfnW1 b)
          && finiteMatrix (bgFfnW2 b)
          && finiteVector (bgFfnB1 b)
          && finiteVector (bgFfnB2 b)
          && finiteVector (bgAttnLnGamma b)
          && finiteVector (bgAttnLnBeta b)
          && finiteVector (bgFfnLnGamma b)
          && finiteVector (bgFfnLnBeta b)
      headGradNonZero =
        norm_2 (LA.flatten (ggHead grads)) > 0
          && norm_2 (ggHeadB grads) > 0
          && norm_2 (ggLnGamma grads) > 0
      checks =
        [ ("forward shape [3,4]", shapeOk),
          ("forward finite", finiteLogits),
          ("forward deterministic", deterministic),
          ("forward golden logits", goldenOk),
          ("ce golden loss", ceGoldenOk),
          ("ce grad finite", ceGradFinite),
          ("ce grad sums to zero", ceGradZeroSum),
          ("backward loss finite", lossFinite),
          ("backward loss matches forward CE", lossMatchesCe),
          ("backward golden loss", lossGoldenOk),
          ("backward block count 1", blocksOk),
          ("backward gradient shapes", gradShapesOk),
          ("backward block shapes", blockShapesOk),
          ("backward gradients finite", gradsFinite),
          ("head/output gradients non-zero", headGradNonZero)
        ]
      passed = all snd checks
  mapM_
    ( \(name, ok) ->
        putStrLn $ (if ok then "PASS " else "FAIL ") ++ name
    )
    checks
  putStrLn $
    "  logits = "
      ++ show (toList (LA.flatten logits))
      ++ "\n  loss = "
      ++ show loss
  if passed
    then putStrLn "circuits-llm gpt fixture: all ok"
    else do
      putStrLn "circuits-llm gpt fixture: failures present"
      exitFailure
