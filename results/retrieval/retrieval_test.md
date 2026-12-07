| model | captions_per_image | reranker | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | rerank_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 1 | - | 789 | 3156 | 97.0 | 29.6 | 48.2 | 56.8 | 38.8 | 6 | 1 | 8174 | 30.1 | 1 | 0 | 33.5 |
| cnn_lstm | 1 | - | 789 | 3156 | 47.5 | 4.0 | 13.2 | 21.4 | 9.9 | 48 | 1 | 8174 | 30.6 | 1.1 | 0 | 33.2 |
| cnn_trf | 5 | - | 789 | 3156 | 71.6 | 8.2 | 21.7 | 32.2 | 16.1 | 25 | 1 | 8174 | 30.4 | 6.7 | 0 | 38.8 |
| vit_trf | 5 | - | 789 | 3156 | 72.0 | 14.3 | 35.0 | 47.0 | 25.0 | 12 | 1 | 8174 | 30.1 | 6.7 | 0 | 40.2 |
| qwen | 1 | - | 789 | 3156 | 80.3 | 20.6 | 40.6 | 49.9 | 30.7 | 10.5 | 1 | 8174 | 30.4 | 1.1 | 0 | 32.9 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
