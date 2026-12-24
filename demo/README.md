# Chess Policy · IT3160

**Trình chiếu ngay** — Mở `offline.html` trong trình duyệt, nhấn Phát. Ván 6 gặp Greedy kết thúc sau 18 lượt đơn. Tạm dừng và chọn Mã hóa để xem đúng trạng thái đang phát. Kênh 0 là tốt bên đi, kênh 6 là tốt đối phương. Khi Đen đi, tensor xoay 180°. Ô chọn hành động mặc định là nước tiếp theo trong PGN. Bản này chỉ phát lại 11 ván đã chọn, không suy luận.

**Chạy mô hình trên Mac** — Từ thư mục gốc, chạy `bash demo/run.command` rồi mở http://127.0.0.1:3160. Lần đầu cần mạng để uv tạo môi trường riêng tại demo/.venv và tải best_model.pt từ vohuutridung/IT3160. Các lần sau dùng lại checkpoint ở checkpoints/best_model.pt. Nếu có sẵn môi trường dự án, dùng `python demo/app.py --download` hoặc `python demo/app.py --checkpoint /path/to/best_model.pt`. Không cần tập train hay Stockfish.

Chỉ trình diễn AI khi thấy “ResNet · CPU”. Chọn ô xuất phát rồi ô đích. Mặc định bạn đi Trắng, AI đáp Đen. Tắt tự đáp để dừng xem Top-5 của Đen rồi nhấn “AI đi một nước”. Mỗi xác suất là xác suất chọn nước đi sau legal mask. Chọn một dòng để thực hiện nước đó. Tab Mã hóa dùng chung bàn cờ. Từ Phát lại, chọn Dự đoán để trở về ván riêng. Chế độ chơi dùng argmax thuần và luật kết thúc tự động của python-chess, không dùng bộ tránh lặp của arena.

Nếu thiếu PyTorch hoặc checkpoint, ứng dụng cho phép đi thủ công và xem lại 500 ván, đồng thời ghi lỗi ở terminal. Chạy `python demo/export.py` để tạo lại offline.html sau khi sửa giao diện.

### Đấu trực tiếp

Chạy lại `bash demo/run.command`, tải lại trang và chọn **Đấu AI**. Chọn Random, Greedy hoặc Stockfish, màu quân của ResNet và tốc độ. Nhấn **Bắt đầu** để chạy liên tục hoặc **Đi một nước** để lần lượt chạy từng bên. **Ván mới** đặt lại bàn cờ và cho đổi đối thủ. Chuyển tab sẽ tạm dừng trận. Bảng Top 5 giữ dự đoán ở lượt gần nhất của ResNet. Nước được chọn có thể khác Top 1 do cơ chế tránh lặp của arena.

Trận bắt đầu từ bàn cờ tiêu chuẩn. Mỗi lượt gọi trực tiếp player trong arena, áp dụng luật đòi hòa và giới hạn 300 lượt đơn. Tốc độ hiển thị là khoảng nghỉ giữa hai lượt. Stockfish dùng Elo 1500 và 50 ms mỗi nước. Trên Mac có Homebrew, chạy `brew install stockfish` rồi khởi động lại demo nếu tùy chọn bị mờ. Có thể đặt biến STOCKFISH_PATH trỏ tới file thực thi. Bản offline.html chỉ phát lại.
