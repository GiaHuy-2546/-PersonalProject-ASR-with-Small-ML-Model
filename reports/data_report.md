# Data Report

> **Lưu ý trung thực dữ liệu**: Bộ dữ liệu hiện tại là **synthetic_fixture** (tự sinh bằng sóng formant + pitch contour) chỉ để kiểm tra đường ống end-to-end, unit test và học kiến trúc. **Chưa có dataset tiếng Việt thật được tải về.**

## Thống kê
- Đơn vị (unit): `syllable`
- Sample rate: `16000 Hz` (mono PCM 16-bit)
- Vocab size (bao gồm PAD/UNK/BOS/EOS): `24` (20 âm tiết)
- Isolated words (train): `240` files
- Continuous train: `108` câu (`317` cropped segments)
- Continuous dev: `20` câu
- Continuous test: `20` câu
- Rejected records: `0`

## Phân chia người nói (speaker-disjoint)
- Train speakers: `['syn_spk01', 'syn_spk02', 'syn_spk03', 'syn_spk04', 'syn_spk05', 'syn_spk06']`
- Dev speakers: `['syn_spk07', 'syn_spk08']`
- Test speakers: `['syn_spk09', 'syn_spk10']`

## Danh sách âm tiết (vocab)
bật, tắt, đèn, lên, xuống, mở, đóng, cửa, quạt, tăng, giảm, âm, lượng, xin, chào, cảm, ơn, tạm, biệt, nhà
