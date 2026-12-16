| model | captions_per_image | reranker | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | rerank_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 1 | - | 789 | 3156 | 97.0 | 29.6 | 48.2 | 56.8 | 38.8 | 6 | 1 | 8174 | 26 | 1 | 0 | 30.3 |
| cnn_lstm | 1 | - | 789 | 3156 | 29.9 | 2.8 | 10.8 | 18.3 | 8.3 | 48 | 1 | 8174 | 26 | 1 | 0 | 29.7 |
| cnn_trf | 1 | - | 789 | 3156 | 71.6 | 6.2 | 17.5 | 26.3 | 13.0 | 36 | 1 | 8174 | 25.6 | 1 | 0 | 29.3 |
| vit_trf | 1 | - | 789 | 3156 | 72.0 | 11.0 | 27.6 | 37.8 | 19.9 | 19.5 | 1 | 8174 | 25.5 | 1 | 0 | 27.9 |
| qwen | 1 | - | 789 | 3156 | 80.3 | 20.6 | 40.6 | 49.9 | 30.7 | 10.5 | 1 | 8174 | 27.3 | 1.4 | 0 | 30.3 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
