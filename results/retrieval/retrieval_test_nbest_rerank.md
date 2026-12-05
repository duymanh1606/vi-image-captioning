| model | captions_per_image | reranker | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | rerank_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 1 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 97.0 | 22.1 | 39.8 | 49.4 | 31.4 | 11 | 1 | 8174 | 15.7 | 25.4 | 86.8 | 150 |
| cnn_lstm | 5 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 41.6 | 2.5 | 9.0 | 15.9 | 7.4 | 53 | 1 | 8174 | 15.2 | 177.3 | 102.2 | 361.8 |
| cnn_trf | 5 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 71.6 | 6.5 | 18.3 | 27.5 | 13.9 | 28.5 | 1 | 8174 | 15.1 | 176.3 | 140.1 | 407.3 |
| vit_trf | 5 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 72.0 | 10.8 | 29.6 | 41.5 | 21.1 | 15 | 1 | 8174 | 15.1 | 177.4 | 132.8 | 392.4 |
| qwen | 1 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 80.3 | 16.5 | 34.9 | 45.6 | 26.2 | 13 | 1 | 8174 | 16.1 | 27.5 | 56.7 | 140.1 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
