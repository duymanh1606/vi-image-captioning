| model | params_m | lora_params_m | decode | load_s | caption_ms_p50 | caption_ms_p95 | img_per_s | peak_vram_gb | embed_per_s | embed_upsert_per_s | query_encode_p50_ms | search_p50_ms | query_total_p95_ms | corpus_size | R@10 | CIDEr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit_trf | 104.6 | 0.0 | beam 3, rp 1.2 | 7.6 | 95.4 | 108.7 | 10.44 | 0.44 | 323.4 | 68.3 | 30.1 | 6.7 | 40.2 | 8174 | 38.8 | 1.4844 |
| cnn_trf | 61.9 | 0.0 | beam 3, rp 1.5 | 3.1 | 97.6 | 112.5 | 10.15 | 0.27 | 337.8 | 69.5 | 30.4 | 6.7 | 38.8 | 8174 | 25.9 | 1.0956 |
| cnn_lstm | 48.8 | 0.0 | beam 5, rp 1.2 | 2.5 | 123.8 | 187.8 | 8.09 | 0.22 | 272.5 | 58.9 | 30.6 | 1.1 | 33.2 | 8174 | 21.4 | 1.0296 |
| qwen | 2230.1 | 16.82 | greedy, 4-bit | 28.0 | 1745.9 | 2234.4 | 0.56 | 2.06 | 329.9 | 67.7 | 30.4 | 1.1 | 32.9 | 8174 | 49.9 | 1.6311 |

GPU: Tesla T4 | batch 1 | cnn_lstm đo lại hôm nay trên 200 ảnh test đầu (sau 3 ảnh khởi động), các mô hình khác giữ số đo sinh caption 4/12 (cùng GPU T4) | nhúng: 2000 caption bằng BAAI/bge-m3 | độ trễ truy vấn từ retrieval_test, R@10 từ retrieval_test_pred (lần chạy này) | CIDEr: script repo (theo âm tiết), cnn_lstm tính trên predictions.csv mới
