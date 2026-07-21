# Poppler trên macOS — không vendor binary

Binary poppler build qua Homebrew phụ thuộc động vào các `.dylib` khác trong
`/opt/homebrew/...` (vd `libpoppler.dylib`, `liblcms2.dylib`) — copy riêng file
thực thi sẽ chạy lỗi `dylib not found` trên máy không có đúng các gói Homebrew
này. Không có bản build tĩnh (static) đáng tin cậy cho macOS như Windows.

**Giải pháp áp dụng:** Chỉ cần chạy lệnh `setup_and_run.sh` sẽ tự kiểm tra và cài poppler qua
Homebrew nếu chưa có (`brew install poppler`), thay vì đóng gói binary vào
thư mục này.

Yêu cầu: máy Mac chạy công cụ cần có Homebrew (https://brew.sh). Hầu hết máy
Mac dùng cho công việc văn phòng/dev đã có sẵn; nếu chưa, `setup_and_run.sh`
sẽ báo lỗi rõ ràng và hướng dẫn cài Homebrew trước khi chạy lại.
