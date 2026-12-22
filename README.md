# FLAN-T5-XL Dialogue Summarization with QLoRA

Fine-tuning **FLAN-T5-XL** for dialogue summarization using **QLoRA**, 4-bit quantization, and Hugging Face PEFT.

This project explores parameter-efficient fine-tuning of a large language model for a specialized summarization task, comparing the original model against its fine-tuned version using ROUGE metrics.

## Project Overview

The goal is to improve FLAN-T5-XL's ability to summarize everyday conversations while keeping the number of trainable parameters relatively small.

Instead of fine-tuning the entire model, this project uses QLoRA to load the base model in 4-bit precision and train lightweight LoRA adapters.

## Model and Dataset

| Component | Details |
|---|---|
| Base model | [google/flan-t5-xl](https://huggingface.co/google/flan-t5-xl) |
| Dataset | [DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) |
| Task | Dialogue summarization |
| Fine-tuning method | QLoRA |
| Quantization | 4-bit NF4 with double quantization |
| Framework | Hugging Face Transformers and PEFT |

### Dataset preparation

The project uses a subset of DialogSum:

| Split | Examples used |
|---|---:|
| Training | 1,000 |
| Validation | 300 |
| Testing | 400 |

Five instruction templates were used during training to introduce some prompt variation. A consistent summarization prompt was used during validation and testing.

## Fine-Tuning Configuration

The model was loaded using 4-bit NF4 quantization with double quantization.

LoRA configuration:

| Parameter | Value |
|---|---|
| Rank (`r`) | 16 |
| LoRA alpha | 32 |
| Target modules | All linear layers |
| Dropout | 0.05 |
| Bias | None |
| Task type | Sequence-to-sequence |

Approximately **1.23% of the model parameters** were trainable.

### Training configuration

- Epochs: 3
- Learning rate: 1e-4
- Per-device batch size: 1
- Gradient accumulation steps: 8
- Effective batch size: 8
- Optimizer: Paged AdamW 8-bit
- Gradient checkpointing: Enabled

Training was performed using a GPU runtime in Google Colab.

## Evaluation

The original and fine-tuned models were evaluated on the same 250-example subset of the DialogSum test split, using the same generation settings.

ROUGE metrics were used to compare the generated summaries against the reference summaries.

### Results

| Metric | Original Model | Fine-Tuned Model |
|---|---:|---:|
| ROUGE-1 | 0.2627 | 0.4662 |
| ROUGE-2 | 0.0977 | 0.2067 |
| ROUGE-L | 0.2277 | 0.3844 |
| ROUGE-Lsum | 0.2278 | 0.3838 |

![ROUGE comparison between the original and fine-tuned models](results/rouge_comparison.png)

The fine-tuned model achieved higher scores across all four ROUGE metrics on this evaluation subset.

**Note:** These results are based on 250 test examples, not the complete DialogSum test split. They should be interpreted as subset evaluation results.

## Sample Predictions

The following examples illustrate the difference between the original and fine-tuned models.

### Example 1

**Dialogue**

> #Person1#: I want to send this package by first-class mail.  
> #Person2#: Do you want it insured?  
> #Person1#: Yes, for 50 dollars, please. I'd also like some stamps--a book of 22 and three airmail.  
> #Person2#: You'll have to get those at the stamp window over there, next to general delivery.  
> #Person1#: Can I get money orders there, too?  
> #Person2#: No, that's to the left, three windows down the hall.

**Reference summary**

> #Person1# is sending a package with the help of #Person2#.

**Original model**

> #Person1#: I want to send this package by first-class mail. I'd also like some stamps--a book of 22 and three airmail. You can get those at the stamp window over there, next to general delivery. You can also get money orders there, three windows down the hall.

**Fine-tuned model**

> #Person1# wants to send a package by first-class mail and get some stamps. #Person2# tells #Person1# where to get them.

### Example 2

**Dialogue**

> #Person1#: Lily, can you take part in our picnic this weekend?  
> #Person2#: That sounds great. Where are you going?  
> #Person1#: I think we can go to the river, go around and have supper.  
> #Person2#: What should I bring?  
> #Person1#: Nothing. Just wear comfortable clothes and good shoes for walking. We'll bring everything.

**Reference summary**

> #Person1# invites Lily to picnic this weekend. Lily accepts.

**Original model**

> #Person1# and #Person2# are going for a picnic this weekend.

**Fine-tuned model**

> #Person1# invites Lily to a picnic this weekend.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- BitsAndBytes
- Hugging Face Datasets
- Evaluate and ROUGE
- Google Colab

## Repository Structure

```text
flan-t5-xl-qlora-dialogsum/
│
├── notebooks/
│   └── PEFT_QLoRA.ipynb
│
├── results/
│   └── rouge_comparison.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Running the Project

1. Open the notebook in Google Colab.
2. Enable a GPU runtime.
3. Install the required dependencies.
4. Run the notebook cells in order to load the dataset, prepare the model, and configure QLoRA.
5. Train the LoRA adapters.
6. Evaluate the original and fine-tuned models using the test subset.

The notebook contains the full training and evaluation workflow.

## Limitations and Future Improvements

- Evaluate on the complete DialogSum test split.
- Experiment with different LoRA ranks and learning rates.
- Compare additional prompt templates.
- Explore other parameter-efficient fine-tuning configurations.
- Publish the trained adapter separately for reproducible inference.

## Acknowledgments

- [FLAN-T5](https://huggingface.co/google/flan-t5-xl) by Google.
- [DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) dataset.
- Hugging Face Transformers and PEFT libraries.

Dataset and model licenses apply; please refer to their respective model and dataset cards.
