-- | Tiny deterministic GPT fixture shared by the registered oracles.
--
-- No filesystem (/tmp) reads and no random weight generation: every weight
-- and input is a fixed literal so the expected logits and loss are stable.
module GptFixture
  ( tinyConfig,
    tinyModel,
    tinyInputIds,
    tinyTargetIds,
    goldenLogits,
    goldenLoss,
  )
where

import Circuit.LLM.GPT
  ( FeedForward (..),
    Gpt (..),
    GptConfig (..),
    TransformerBlock (..),
  )
import Numeric.LinearAlgebra (Matrix, fromList, fromLists)

tinyConfig :: GptConfig
tinyConfig =
  GptConfig
    { gptVocabSize = 4,
      gptNEmbd = 2,
      gptNHead = 1,
      gptNLayer = 1
    }

tinyInputIds :: [Int]
tinyInputIds = [0, 1, 2]

tinyTargetIds :: [Int]
tinyTargetIds = [1, 2, 3]

-- | Fixed golden logits for 'forward tinyConfig tinyModel tinyInputIds'.
goldenLogits :: Matrix Double
goldenLogits =
  fromLists
    [ [0.509997500003728, -0.6199970000044737, 0.529997500003728, 0.25999850000223684],
      [0.5099975000035426, -0.6199970000042512, 0.5299975000035426, 0.2599985000021256],
      [-0.4899975000057602, 0.5799970000069122, -0.46999750000576024, -0.3399985000034561]
    ]

-- | Fixed golden cross-entropy loss for the fixture logits/targets.
goldenLoss :: Double
goldenLoss = 1.6816098499823404

tinyModel :: Gpt
tinyModel =
  Gpt
    { gptWte =
        fromLists
          [ [0.1, -0.2],
            [0.3, 0.4],
            [-0.5, 0.6],
            [0.7, -0.8]
          ],
      gptWpe =
        fromLists
          [ [0.05, 0.01],
            [-0.02, 0.03],
            [0.04, -0.05],
            [0.0, 0.0]
          ],
      gptBlocks = [tinyBlock],
      gptLnGamma = fromList [1.0, 1.0],
      gptLnBeta = fromList [0.0, 0.0],
      gptHead =
        fromLists
          [ [0.2, -0.1, 0.3, 0.4],
            [-0.3, 0.5, -0.2, 0.1]
          ],
      gptHeadB = fromList [0.01, -0.02, 0.03, -0.04]
    }

tinyBlock :: TransformerBlock
tinyBlock =
  TransformerBlock
    { tbAttnWq = fromLists [[0.6, -0.3], [0.2, 0.5]],
      tbAttnWk = fromLists [[0.4, 0.1], [-0.2, 0.7]],
      tbAttnWv = fromLists [[0.3, -0.5], [0.6, 0.2]],
      tbAttnWo = fromLists [[0.8, 0.1], [-0.4, 0.9]],
      tbAttnLnGamma = fromList [1.0, 1.0],
      tbAttnLnBeta = fromList [0.0, 0.0],
      tbFfn =
        FeedForward
          { ffW1 =
              fromLists
                [ [0.05, -0.10, 0.15, -0.20, 0.25, -0.30, 0.35, -0.40],
                  [-0.05, 0.10, -0.15, 0.20, -0.25, 0.30, -0.35, 0.40]
                ],
            ffB1 = fromList (replicate 8 0.0),
            ffW2 =
              fromLists
                [ [0.1, 0.2],
                  [-0.1, 0.3],
                  [0.2, -0.2],
                  [-0.3, 0.1],
                  [0.4, 0.05],
                  [-0.05, 0.25],
                  [0.15, -0.15],
                  [-0.2, 0.35]
                ],
            ffB2 = fromList [0.0, 0.0]
          },
      tbFfnLnGamma = fromList [1.0, 1.0],
      tbFfnLnBeta = fromList [0.0, 0.0]
    }
