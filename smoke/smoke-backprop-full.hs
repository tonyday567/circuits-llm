{-# LANGUAGE OverloadedStrings #-}

-- | Deterministic tiny-model backward oracle.
--
-- Replaces the old /tmp/gpt2-weights version: fixed weights/inputs come from
-- "GptFixture"; checks loss/gradient finiteness and non-zero output-side
-- gradients, and exits non-zero on failure.
module Main (main) where

import Circuit.LLM.Backprop
  ( BlockGrads (..),
    GptGrads (..),
    gptBackward,
  )
import GptFixture
  ( tinyConfig,
    tinyInputIds,
    tinyModel,
    tinyTargetIds,
  )
import Numeric.LinearAlgebra
  ( Matrix,
    Vector,
    norm_2,
    toList,
  )
import Numeric.LinearAlgebra qualified as LA
import System.Exit (exitFailure)
import Text.Printf (printf)

finiteList :: [Double] -> Bool
finiteList = all (\x -> not (isNaN x) && not (isInfinite x))

finiteMatrix :: Matrix Double -> Bool
finiteMatrix = finiteList . toList . LA.flatten

finiteVector :: Vector Double -> Bool
finiteVector = finiteList . toList

main :: IO ()
main = do
  let cfg = tinyConfig
      m = tinyModel
      inputIds = tinyInputIds
      targetIds = tinyTargetIds
      (loss, grads) = gptBackward cfg m inputIds targetIds
      lossOk = not (isNaN loss) && not (isInfinite loss)
      wteNorm = norm_2 (LA.flatten (ggWte grads))
      wpeNorm = norm_2 (LA.flatten (ggWpe grads))
      headNorm = norm_2 (LA.flatten (ggHead grads))
      headBNorm = norm_2 (ggHeadB grads)
      lnGammaNorm = norm_2 (ggLnGamma grads)
      lnBetaNorm = norm_2 (ggLnBeta grads)
      gradsFinite =
        finiteMatrix (ggWte grads)
          && finiteMatrix (ggWpe grads)
          && finiteMatrix (ggHead grads)
          && finiteVector (ggHeadB grads)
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
      nonZeroOut = headNorm > 0 && headBNorm > 0 && lnGammaNorm > 0
      checks =
        [ ("loss finite", lossOk),
          ("all parameter gradients finite", gradsFinite),
          ("output-side gradients non-zero", nonZeroOut)
        ]
  printf "  loss = %.6f\n" loss
  printf "  |grad(Wte)|  = %.6f\n" wteNorm
  printf "  |grad(Wpe)|  = %.6f\n" wpeNorm
  printf "  |grad(head)| = %.6f\n" headNorm
  printf "  |grad(head_b)| = %.6f\n" headBNorm
  printf "  |grad(ln_gamma)| = %.6f\n" lnGammaNorm
  printf "  |grad(ln_beta)| = %.6f\n" lnBetaNorm
  case ggBlocks grads of
    (bg : _) -> do
      printf "  block 0 |grad(Wq)| = %.6f\n" (norm_2 (LA.flatten (bgAttnWq bg)))
      printf "  block 0 |grad(Wo)| = %.6f\n" (norm_2 (LA.flatten (bgAttnWo bg)))
    _ -> putStrLn "  no block grads"
  mapM_
    ( \(name, ok) ->
        putStrLn $ (if ok then "  PASS " else "  FAIL ") ++ name
    )
    checks
  if all snd checks
    then putStrLn "\n  Tiny backprop oracle green."
    else exitFailure
