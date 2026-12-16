| model | captions_per_image | reranker | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | rerank_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 1 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 97.0 | 21.8 | 39.8 | 49.4 | 31.2 | 11 | 1 | 8174 | 26 | 1.4 | 63.2 | 109.4 |
| cnn_lstm | 5 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 29.9 | 3.0 | 11.0 | 18.4 | 8.7 | 38 | 1 | 8174 | 25.7 | 7.1 | 81.7 | 216 |
| cnn_trf | 5 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 71.6 | 5.7 | 17.4 | 27.1 | 13.1 | 28 | 1 | 8174 | 21.4 | 7.2 | 228.9 | 357.2 |
| vit_trf | 5 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 72.0 | 9.6 | 28.4 | 40.8 | 19.9 | 15 | 1 | 8174 | 21.7 | 7.5 | 216.8 | 351.5 |
| qwen | 1 | BAAI/bge-reranker-v2-m3 | 789 | 3156 | 80.3 | 15.9 | 34.7 | 45.6 | 25.8 | 13 | 1 | 8174 | 27.2 | 1.6 | 42.4 | 95.4 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
