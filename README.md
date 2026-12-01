# RePD: Reliable Pseudo-label Construction and Dynamic Inference for Transductive Zero-shot Aspect-based Sentiment Quadruple Prediction

<a href="https://ieeexplore.ieee.org/abstract/document/11690481">RePD</a> is a cooperative framework for **transductive zero-shot Aspect Sentiment Quadruple Prediction (ASQP)**. It extracts the aspect term, aspect category, sentiment polarity, and opinion term from a review.

![Overview of the RePD framework](framework.png)

## Method

1. **Pseudo-label Construction.** The AMR Refinement Unit (ARU) parses unlabeled data and uses the LLM Refiner to semantically correct erroneous AMR graphs. The LLM Summarizer generates pseudo-labels using refined AMR graphs. Self-Consistency Voting (SCV) improves consistency, and the Rule-based Data Evaluator (RDE) filters out noisy pseudo-labels.
2. **Dynamic Inference.** We directly use reliable pseudo-labels as final predictions. For instances in the unreliable subset, the LLM Summarizer performs retrieval-augmented inference using the original sentence, refined AMR graph, and demonstrations from the reliable pseudo-labeled dataset.

## Installation

Run this command from the repository root.

```bash
python -m pip install -r requirement.txt
```

### SPRING checkpoint

Download the SPRING model weights from the [AMRLib SPRING release page](https://github.com/bjascob/amrlib-models/releases/tag/model_parse_spring-v0_1_0).

### LLM configuration

In [llm_config.py](llm_config.py), set `API_KEY` and `BASE_URL` for your OpenAI-compatible provider, and set `DEFAULT_MODEL` to a model available from that provider. Use `--model` on an individual LLM stage to override the default.

## Datasets

The examples use the test split as unlabeled input. The AMR parser reads the review text before the `####` delimiter. The demonstrations used during inference come from `reliable.txt`.

| Dataset | Test file | `--dataset` |
| --- | --- | --- |
| ASQP Rest15 | [`dataset/asqp/rest15/test.txt`](dataset/asqp/rest15/test.txt) | `rest15` |
| ASQP Rest16 | [`dataset/asqp/rest16/test.txt`](dataset/asqp/rest16/test.txt) | `rest16` |
| ACOS Rest16 | [`dataset/acos/rest16/test.txt`](dataset/acos/rest16/test.txt) | `acos` |

## Usage

Run the four commands in order for ASQP Rest15. Each stage writes the files used by the next stage.

```bash
python ARU_amr_parser.py --input dataset/asqp/rest15/test.txt --output runs/rest15/amr.txt --model-dir SPRING
python ARU_llm_refiner.py --input runs/rest15/amr.txt
python SCV_RDE.py --input runs/rest15/amr.txt --dataset rest15 --k 3 --q 2
python Dynamic_inference.py --input runs/rest15/amr.txt --dataset rest15 --k 3 --q 2
```

| Script | Inputs | Outputs under `runs/rest15/` |
| --- | --- | --- |
| `ARU_amr_parser.py` | Test reviews and the SPRING checkpoint | `amr.txt` |
| `ARU_llm_refiner.py` | `amr.txt` | `spell_analysis.txt`, `amr-llm.txt` |
| `SCV_RDE.py` | `amr.txt`, `spell_analysis.txt`, `amr-llm.txt` | `k3-q2/pseudo-k3.txt`, `k3-q2/pseudo-k3-q2.txt`, `k3-q2/reliable.txt` |
| `Dynamic_inference.py` | `amr.txt`, `spell_analysis.txt`, `amr-llm.txt`, `k3-q2/reliable.txt` | `k3-q2/predictions.txt` |

For each run, keep `--k` and `--q` consistent. Results are saved in a directory named for the K/Q pair, such as `k3-q2/`.


## Acknowledgments

RePD uses the SPRING AMR parser made available through AMRLib. [SPRING](https://github.com/SapienzaNLP/spring) · [AMRLib](https://github.com/bjascob/amrlib)

## Cite

```
@ARTICLE{11690481,
  author={Lu, Heng-yang and Jiang, Yun-fan and Liu, Tian-ci and Fang, Wei and Wang, Chongjun},
  journal={IEEE Transactions on Affective Computing}, 
  title={RePD: Reliable Pseudo-label Construction and Dynamic Inference for Transductive Zero-shot Aspect-based Sentiment Quadruple Prediction}, 
  year={2026},
  volume={},
  number={},
  pages={1-15},
  keywords={Modeling;Labeling;Large language models;Poles and zeros;Computational linguistics;Conferences;Refining;Construction;Sentiment analysis;Filtering;Prompt Engineering;Large Language Model;Transductive zero-shot learning;Aspect-based Sentiment Quadruple Prediction},
  doi={10.1109/TAFFC.2026.3733678}}
```

Contact: jiangyunfan@stu.jiangnan.edu.cn

If you encounter any difficulties or problems while using our code, please feel free to contact us. If you find our paper or code helpful, please give us a like. ❤️

