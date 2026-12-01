| model | n_images | n_queries | unique_captions | R@1 | R@5 | R@10 | MRR | MedR | db_agree@10 | corpus_size | encode_p50_ms | search_p50_ms | total_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human | 789 | 3156 | 97.0 | 29.6 | 48.2 | 56.8 | 38.8 | 6 | 1 | 8174 | 28.3 | 43.3 | 74.5 |
| cnn_lstm | 789 | 3156 | 42.2 | 2.7 | 9.1 | 14.3 | 7.2 | 67 | 1 | 789 | 25.9 | 4.5 | 32.5 |
| cnn_trf | 789 | 3156 | 71.7 | 5.9 | 16.8 | 25.9 | 12.7 | 36 | 1 | 789 | 25.8 | 4.5 | 32.3 |
| vit_trf | 789 | 3156 | 72.9 | 12.1 | 28.8 | 38.8 | 21.0 | 19 | 1 | 789 | 25.7 | 4.4 | 31.7 |
| qwen | 789 | 3156 | 80.3 | 20.6 | 40.6 | 49.9 | 30.7 | 10.5 | 1 | 789 | 25.6 | 4.4 | 32.5 |

Text encoder: BAAI/bge-m3 | split test | R@K, MRR, unique_captions tính theo %. Ngẫu nhiên: R@1 ≈ 0.1, R@5 ≈ 0.6, R@10 ≈ 1.3. Độ trễ đo trên cuda, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model.
