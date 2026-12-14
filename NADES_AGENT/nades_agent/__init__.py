# -*- coding: utf-8 -*-
"""NADES-Agent: một LLM (diễn giải câu hỏi, trình bày câu trả lời) gọi hai công cụ tính toán (Tính chất, Sàng lọc; Sàng lọc có hai
chế độ, chế độ quanh một chất là chức năng trọng tâm từ 09/10/2026 tối, gộp 10/10), dùng mô hình được chọn của bốn tính chất của DES_MPL.

Gói này CHỈ ĐỌC mã lõi (`src/training_v2`, `src/modeling_core`) và dữ liệu
(`data/raw/DATA_SACH_FINAL`). Không sửa tệp nào trong đó, vì các tệp ấy nằm
trong vân tay của lưới: sửa là mọi kết quả dò và lưới mất hiệu lực.
Thiết kế: `NADES_AGENT/CAC_TAC_TU_NADES_AGENT.md`, kế hoạch: `KE_HOACH_NADES_AGENT.md`.
"""
import sys
from pathlib import Path

GOC_DES = Path(__file__).resolve().parents[2]          # DES_MPL
THU_MUC_AGENT = Path(__file__).resolve().parents[1]    # DES_MPL/NADES_AGENT
if str(GOC_DES) not in sys.path:
    sys.path.insert(0, str(GOC_DES))
