# Train your Qwen3.5-9B adapter on Modal

Each club member runs one experiment in their own Modal workspace. You start from the same Qwen3.5-9B model, apply your assigned data-selection method, and train on the examples it selects. Your result is a **LoRA adapter** — a small set of learned weights that you load alongside Qwen to get your fine-tuned model. The trainer creates it for you.

## 1. Find your starting code

Cloning the repo gives you your own copy of the [training template](../train_modal.py). It connects to Modal, starts one L4 GPU, loads Qwen, trains the adapter, and saves it. The six filter files below are starter code for members to implement.

| Your method | What you build |
|---|---|
| [LLM-as-a-judge](../src/filters/llm_judge.py) | Connect a judge model that scores examples. Keep the ones above your threshold. |
| [Uncertainty](../src/filters/uncertainty.py) | Use a scoring model’s confidence to rank or select examples. |
| [Shapley](../src/filters/shapley.py) | Estimate which examples improve validation performance. This may take several runs with a smaller model. |
| [Multi-dimensional quality](../src/filters/multidim.py) | Select a subset using quality, complexity, and diversity. |
| [Difficulty](../src/filters/difficulty.py) | Select examples by how hard their answers are for a model to predict. Some variants train a scoring model first. |
| [Bilevel](../src/filters/bilevel.py) | Use validation feedback to learn which examples to select or how much weight to give them during training. |

**If your method produces a fixed subset**, save it as `data/filtered/<method>/<name>.jsonl` and use the template as supplied. This also works for bilevel methods that finish selecting before the Qwen run.

For example, once your judge is connected, this command writes the filtered file used in step 4.

```powershell
python -m src.filter_data --method llm_judge --input data/raw/sam.jsonl --output data/filtered/llm_judge/sam.jsonl
```

**If your method changes weights or sampling during training**, copy `train_modal.py` to a method-specific file beside it, such as `train_bilevel.py`. In that copy, update `to_conversation` to preserve any fields your method needs, then customize the loss or sampler in `train()`. The standard trainer ignores scores in `meta`. Use separate validation data for selection and reserve the shared test set for final evaluation.

## 2. Connect your Modal workspace once

1. Sign up for Modal or use your existing account. Modal creates a personal workspace at signup. Add a payment method under **Billing** for GPU access. Your runs use that workspace’s billing. [Workspaces](https://modal.com/docs/guide/workspaces) · [GPU requirements](https://modal.com/docs/guide/gpu)
2. With Git and Python installed, open PowerShell in your copy of the repo. For a first checkout, run `git clone https://github.com/uoft-tmi/synthetic-data-quality-screening.git` and then `cd synthetic-data-quality-screening`.
3. Run the commands below. Select your own workspace when the browser opens. The template creates the storage volume on your first run.

```powershell
python -m pip install modal
python -m modal setup
```

## 3. Test the connection and trainer

From the repo root, set `$trainer` to the filename you will use for both runs. Choose a fresh run name with your name, method, and attempt number. The example below runs two training steps on the three examples included in the repo. If your custom trainer needs extra fields or validation data, use a small sample in its required format.

```powershell
$trainer = "train_modal.py"
$run = "sam-llm-judge-01"
python -m modal run $trainer --data data/raw/_example.jsonl --run-name "${run}-smoke" --smoke-test
```

Wait for **Adapter saved** before launching the full run. Keep the same PowerShell window open for step 4.

## 4. Train on your data and keep the result

Set `$data` to your actual training file. Each line needs an `id`, an `instruction`, and an `output`. Put any passage or extra context in `input`. The trainer checks the file locally, uploads it to your workspace, and starts training.

```powershell
$data = "data/filtered/llm_judge/sam.jsonl"
python -m modal run $trainer --data $data --run-name $run
```

Leave the terminal open until **Adapter saved** appears. Then download your adapter.

```powershell
python -m modal volume get qwen35-training "runs/$run/adapter" "./${run}-adapter"
```

Keep the folder containing `adapter_model.safetensors` and `adapter_config.json`. To compare filters, start from the same raw examples and keep the shared training settings where your method allows. Record your method, dataset, run name, and any trainer changes. Evaluate each adapter with the same Qwen3.5-9B base model and shared test set.
