| model | captions_per_image | reranker | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | rerank_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 1 | - | 789 | 3156 | 97.0 | 29.6 | 48.2 | 56.8 | 38.8 | 6 | 1 | 8174 | 26.3 | 1.4 | 0 | 30.6 |
| cnn_lstm | 5 | - | 789 | 3156 | 29.9 | 4.1 | 13.6 | 21.6 | 10.4 | 37 | 1 | 8174 | 26.6 | 6.9 | 0 | 37.3 |
| cnn_trf | 5 | - | 789 | 3156 | 71.6 | 8.2 | 21.7 | 32.2 | 16.1 | 25 | 1 | 8174 | 25.3 | 6.2 | 0 | 34 |
| vit_trf | 5 | - | 789 | 3156 | 72.0 | 14.3 | 35.0 | 47.0 | 25.0 | 12 | 1 | 8174 | 25.7 | 6.2 | 0 | 34.1 |
| qwen | 1 | - | 789 | 3156 | 80.3 | 20.6 | 40.6 | 49.9 | 30.7 | 10.5 | 1 | 8174 | 25.6 | 0.9 | 0 | 29.9 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
