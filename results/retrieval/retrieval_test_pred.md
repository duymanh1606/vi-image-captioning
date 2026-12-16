| model | captions_per_image | reranker | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | rerank_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn_lstm | 1 | - | 789 | 3156 | 29.1 | 2.9 | 10.7 | 18.0 | 8.3 | 48 | 1 | 789 | 25.6 | 0.2 | 0 | 28.1 |
| cnn_trf | 1 | - | 789 | 3156 | 71.7 | 5.9 | 16.8 | 25.9 | 12.7 | 36 | 1 | 789 | 25.4 | 0.2 | 0 | 28.6 |
| human | 1 | - | 789 | 3156 | 97.0 | 29.6 | 48.2 | 56.8 | 38.8 | 6 | 1 | 8174 | 25.9 | 0.9 | 0 | 30.8 |
| qwen | 1 | - | 789 | 3156 | 80.3 | 20.6 | 40.6 | 49.9 | 30.7 | 10.5 | 1 | 789 | 25.3 | 0.2 | 0 | 28.9 |
| qwen_zeroshot | 1 | - | 789 | 3156 | 99.5 | 18.6 | 38.9 | 49.0 | 28.9 | 11 | 1 | 789 | 25.5 | 0.2 | 0 | 29.1 |
| vit_trf | 1 | - | 789 | 3156 | 72.9 | 12.1 | 28.8 | 38.8 | 21.0 | 19 | 1 | 789 | 25.2 | 0.2 | 0 | 28.6 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
