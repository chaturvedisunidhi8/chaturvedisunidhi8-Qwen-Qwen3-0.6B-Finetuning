1)Qwen3-0.6B: Qwen/Qwen3-0.6B, Apache 2.0 license, 0.6B parameters, 28 layers, 32,768 context. It needs transformers >= 4.51.0.

2)Dolly 15K: databricks/databricks-dolly-15k, CC BY-SA 3.0 license, 15,011 rows, fields instruction, context, response, category, 8 categories. You must credit Databricks and Wikipedia. Cleaned data shared with others must stay under the same license.

3)Chat template: use tokenizer.apply_chat_template. I chose enable_thinking=False (no reasoning block) for training, evaluation and inference. Loss must cover assistant tokens only. You must check the token labels in Phase 3.

4)Libraries and GPU: New GPU route (section 6):
Primary: Google Colab free tier, one NVIDIA T4 16 GB, no cost.
Local laptop: coding, data checks and light CPU tests only. No training on CPU.
Fallback: Kaggle Notebooks, one T4 16 GB (about 30 GPU hours per week), if Colab free GPU is often unavailable.
RunPod and other paid GPUs are removed from the plan.
Colab rules added:

Keep the notebook in Google Drive and set the runtime to T4 GPU.
Mount Google Drive and save checkpoints there every N steps, because the Colab disk is temporary.
Install the same pinned versions as local (requirements.txt).
Train with FP16, not BF16. The free T4 does not support BF16.
Effective batch 16 = micro-batch 2 × gradient accumulation 8.

5)File: it also has a risk list (12 risks) and 5 open questions for later phases.