| model | params_m | lora_params_m | decode | load_s | caption_ms_p50 | caption_ms_p95 | img_per_s | peak_vram_gb | embed_per_s | embed_upsert_per_s | query_encode_p50_ms | search_p50_ms | query_total_p95_ms | corpus_size | R@10 | CIDEr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vit_trf | 104.6 | 0.0 | beam 3, rp 1.2 | 7.6 | 95.4 | 108.7 | 10.44 | 0.44 | 323.4 | 68.3 | 29.2 | 44.8 | 78.0 | 8174 | 38.8 | 1.4844 |
| cnn_trf | 61.9 | 0.0 | beam 3, rp 1.5 | 3.1 | 97.6 | 112.5 | 10.15 | 0.27 | 337.8 | 69.5 | 29.3 | 45.4 | 79.7 | 8174 | 25.9 | 1.0956 |
| cnn_lstm | 48.1 | 0.0 | beam 5, rp 1.0 | 2.9 | 35.0 | 39.3 | 28.16 | 0.21 | 332.1 | 64.1 | 29.2 | 44.8 | 82.7 | 8174 | 14.3 | 0.6532 |
| qwen | 2230.1 | 16.82 | greedy, 4-bit | 28.0 | 1745.9 | 2234.4 | 0.56 | 2.06 | 329.9 | 67.7 | 29.4 | 44.9 | 77.7 | 8174 | 49.9 | 1.6311 |

GPU: Tesla T4
Tesla T4 | batch 1 | sinh caption đo trên 200 ảnh test đầu tiên (theo image_id), sau 3 ảnh khởi động | nhúng: 2000 caption bằng BAAI/bge-m3 | độ trễ truy vấn lấy từ retrieval_test (cell 10), R@10 từ retrieval_test_pred (cell 10b) | params_m: triệu tham số (Qwen tính cả phần 4-bit theo shape gốc)
