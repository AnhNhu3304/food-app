# 🍳 Food Detection & Recipe App

<div align="center">

**Ứng dụng AI nhận diện nguyên liệu từ ảnh và gợi ý công thức nấu ăn Việt Nam**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![React](https://img.shields.io/badge/React-18+-61DAFB.svg)
![Flask](https://img.shields.io/badge/Flask-2.0+-000000.svg)
![YOLO](https://img.shields.io/badge/YOLO-v8-00FFFF.svg)

</div>

---

## 📋 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Tính năng](#-tính-năng)
- [Công nghệ sử dụng](#-công-nghệ-sử-dụng)
- [Yêu cầu hệ thống](#-yêu-cầu-hệ-thống)
- [Cài đặt](#-cài-đặt)
  - [Backend](#1-backend-flask--yolo--lm-studio)
  - [Frontend](#2-frontend-react)
- [Sử dụng](#-sử-dụng)
- [API Documentation](#-api-documentation)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Troubleshooting](#-troubleshooting)
- [Đóng góp](#-đóng-góp)
- [License](#-license)

---

## 🎯 Giới thiệu

**Food Detection & Recipe App** là ứng dụng web thông minh giúp bạn:
- 📸 Chụp ảnh hoặc upload ảnh nguyên liệu có sẵn
- 🔍 Tự động nhận diện nguyên liệu bằng AI (YOLO v8)
- 🤖 Nhận gợi ý công thức món ăn Việt Nam từ AI
- 💬 Tương tác với chatbot để hỏi thêm về cách nấu, thời gian, mẹo vặt

---

## ✨ Tính năng

- ✅ Nhận diện đa nguyên liệu trong một ảnh
- ✅ Gợi ý công thức món ăn Việt Nam phù hợp
- ✅ Chatbot tương tác thông minh
- ✅ Giao diện thân thiện, responsive
- ✅ Upload nhiều ảnh cùng lúc
- ✅ Tùy chỉnh nguyên liệu trước khi tạo công thức

---

## 🛠 Công nghệ sử dụng

### Backend
- **Flask** - Web framework
- **YOLO v8** - Object detection model
- **OpenCV** - Image processing
- **LM Studio** - Local LLM inference
- **Python 3.8+**

### Frontend
- **React 18** - UI framework
- **CSS3** - Styling
- **Fetch API** - HTTP requests

---

## 📦 Yêu cầu hệ thống

| Thành phần | Phiên bản yêu cầu |
|------------|-------------------|
| Python     | 3.8 trở lên       |
| Node.js    | 16 trở lên        |
| npm        | 8 trở lên         |
| RAM        | Tối thiểu 8GB     |
| GPU        | Khuyến nghị (cho YOLO) |

---

## 🚀 Cài đặt

### 1. Backend (Flask + YOLO + LM Studio)

#### Bước 1: Clone repository

```bash
git clone https://github.com/LockMan04/food-app.git
cd food-app
```

#### Bước 2: Tạo virtual environment (khuyến nghị)

```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

#### Bước 3: Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**File `requirements.txt` cần có:**
```txt
flask
flask-cors
ultralytics
opencv-python
pillow
requests
```

#### Bước 4: Chuẩn bị mô hình YOLO

1. Tạo thư mục `models/` trong thư mục gốc (nếu chưa có):
```bash
mkdir models
```

2. Đặt file `best.pt` (YOLO model) vào thư mục `models/`

3. Kiểm tra đường dẫn trong `main.py`:
```python
model = YOLO('./models/best.pt')
```

#### Bước 5: Cài đặt LM Studio

1. Tải **LM Studio** từ: [https://lmstudio.ai/](https://lmstudio.ai/)
2. Cài đặt và mở LM Studio
3. Tải model AI (khuyến nghị: **Gemma 2B** hoặc **Llama 3**)
4. Chạy LM Studio ở chế độ **Local Server**:
   - Mặc định: `http://localhost:1234/v1`
   - Hoặc cấu hình port khác trong `main.py`

#### Bước 6: Chạy Flask server

```bash
python main.py
```

✅ Server chạy tại: **http://localhost:5000**

---

### 2. Frontend (React)

#### Bước 1: Di chuyển vào thư mục frontend

```bash
cd food-app  # Nếu chưa ở trong thư mục
```

#### Bước 2: Cài đặt dependencies

```bash
npm install
```

#### Bước 3: Chạy ứng dụng

```bash
npm start
```

✅ Ứng dụng chạy tại: **http://localhost:3000**

---

## 🎮 Sử dụng

### 1. Upload ảnh nguyên liệu
- Click vào vùng upload ở panel trái
- Chọn một hoặc nhiều ảnh
- Hệ thống tự động nhận diện nguyên liệu

### 2. Tạo công thức món ăn
- Sau khi nhận diện xong, nhấn **"Tạo Công Thức Món Ăn"**
- Đợi AI sinh công thức (hiển thị ở panel phải)

### 3. Tương tác với Chatbot
- Mở rộng phần chat ở dưới công thức
- Hỏi thêm về:
  - ⏱️ Thời gian nấu
  - 🍽️ Khẩu phần ăn
  - 💡 Mẹo vặt khi nấu
  - 🔄 Thay đổi nguyên liệu

### 4. Câu hỏi nhanh
- Sử dụng các câu hỏi gợi ý có sẵn
- Hoặc tự nhập câu hỏi của bạn

---

## 📡 API Documentation

### 1. Nhận diện nguyên liệu

```http
POST /detect
Content-Type: multipart/form-data
```

**Request:**
```
image: <file>
```

**Response:**
```json
{
  "ingredients": ["cà chua", "hành tây", "thịt bò"]
}
```

---

### 2. Lấy danh sách class

```http
GET /classes
```

**Response:**
```json
{
  "classes": ["cà chua", "hành tây", "thịt bò", ...]
}
```

---

### 3. Tạo công thức món ăn

```http
POST /generate-recipe
Content-Type: application/json
```

**Request:**
```json
{
  "ingredients": ["cà chua", "hành tây", "thịt bò"]
}
```

**Response:**
```json
{
  "recipe": "# Món: Bò Xào Cà Chua\n\n## Nguyên liệu:\n- Thịt bò: 300g\n..."
}
```

---

### 4. Tạo câu hỏi thông minh

```http
POST /generate-questions
Content-Type: application/json
```

**Request:**
```json
{
  "ingredients": ["cà chua", "hành tây"]
}
```

**Response:**
```json
{
  "questions": [
    "Thời gian nấu món này là bao lâu?",
    "Có thể thay thế thịt bò bằng gì?"
  ]
}
```

---

## 📁 Cấu trúc dự án

```
food-app/
├── src/
│   ├── App.js              # Main React component
│   ├── App.css             # Styles
│   └── index.js            # Entry point
├── public/
│   └── index.html
├── models/
│   └── best.pt             # YOLO model (bạn cần thêm)
├── main.py                 # Flask backend
├── requirements.txt        # Python dependencies
├── package.json            # Node dependencies
└── README.md               # Tài liệu này
```

---

## 🔧 Troubleshooting

### ❌ Lỗi: "Cannot find module 'flask'"
```bash
pip install flask flask-cors
```

### ❌ Lỗi: "YOLO model not found"
- Kiểm tra file `best.pt` có trong `models/` chưa
- Kiểm tra đường dẫn trong `main.py`

### ❌ Lỗi: "LM Studio connection refused"
1. Mở LM Studio
2. Vào **Local Server** tab
3. Nhấn **Start Server**
4. Kiểm tra port (mặc định: 1234)

### ❌ Lỗi CORS khi gọi API
- Kiểm tra `flask-cors` đã cài chưa:
```bash
pip install flask-cors
```

### ❌ Frontend không kết nối được Backend
- Kiểm tra Flask server đang chạy: `http://localhost:5000`
- Kiểm tra URL trong code React (phải đúng port)

---

## 🤝 Đóng góp

Chúng tôi hoan nghênh mọi đóng góp! Để đóng góp:

1. Fork repository này
2. Tạo branch mới (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push lên branch (`git push origin feature/AmazingFeature`)
5. Tạo Pull Request

---

## 📝 License

Dự án này được phân phối dưới giấy phép **MIT License**.

---

## 📧 Liên hệ

- 🐙 GitHub: [@LockMan04](https://github.com/LockMan04)
- 💬 Issues: [Create an issue](https://github.com/LockMan04/food-app/issues)

---

<div align="center">

**⭐ Nếu thấy hữu ích, hãy cho dự án một star nhé! ⭐**

Made with ❤️ by LockMan04

</div>
