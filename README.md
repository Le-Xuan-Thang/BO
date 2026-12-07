# BO

Tự học Bayesian Optimization với hàm mục tiêu f(x) = sum(x^2).

**Bắt đầu:** mở `docs/index.html` bằng trình duyệt.

## Cấu trúc

```
docs/       index.html (bài hướng dẫn + demo), convergence.png
src/        bài tập: tự viết BO từ đầu (điền các TODO)
examples/   compare.py: code tham khảo so sánh BO, GD, PSO, Random Search
```

## Chạy

```bash
uv sync
uv run python src/main.py              # bài của bạn
uv run python examples/compare.py      # tạo lại số liệu và docs/convergence.png
```

Thứ tự làm bài: `kernels.py` → `sampling.py` → `gp.py` → `acquisition.py` → `main.py`.
