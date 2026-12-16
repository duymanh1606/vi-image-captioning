| run | model | encoder | beam | BLEU-1 | BLEU-4 | CIDEr |
| :-- | :-- | :-- | :-- | --: | --: | --: |
| qwen35_2b/test | qwen35-2b-lora | Qwen/Qwen3.5-2B | 1 | 0.7899 | 0.4722 | 1.6311 |
| vit_s2/test | vit-trf-v1 | openai/clip-vit-base-patch16 | 3 | 0.7441 | 0.4516 | 1.4844 |
| cnn_trf/test | cnn-trf-v1 | resnet101 | 3 | 0.6736 | 0.3494 | 1.0956 |
| cnn_lstm/test | cnn-lstm-v1 | resnet101 | 5 | 0.6867 | 0.3566 | 1.0418 |
| qwen35_2b_zeroshot/test | qwen35-2b-zeroshot | Qwen/Qwen3.5-2B | 1 | 0.3286 | 0.0845 | 0.0862 |
