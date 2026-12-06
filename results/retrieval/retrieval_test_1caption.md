| model | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 789 | 3156 | 97.0 | 29.6 | 48.2 | 56.8 | 38.8 | 6 | 1 | 8174 | 29.3 | 44.7 | 78.6 |
| cnn_lstm | 789 | 3156 | 41.6 | 2.8 | 9.0 | 14.6 | 7.2 | 66.75 | 1 | 8174 | 29.2 | 44.8 | 82.7 |
| cnn_trf | 789 | 3156 | 71.6 | 6.2 | 17.5 | 26.3 | 13.0 | 36 | 1 | 8174 | 29.3 | 45.4 | 79.7 |
| qwen | 789 | 3156 | 80.3 | 20.6 | 40.6 | 49.9 | 30.7 | 10.5 | 1 | 8174 | 29.4 | 44.9 | 77.7 |
| vit_trf | 789 | 3156 | 72.0 | 11.0 | 27.6 | 37.8 | 19.9 | 19.5 | 1 | 8174 | 29.2 | 44.8 | 78 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
