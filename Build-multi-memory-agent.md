# Lab17: Build Multi-Memory Agent với LangGraph
------------------------------
## 🎯 Mục tiêu bài học
Xây dựng một Multi-Memory Agent có khả năng quản lý thông tin linh hoạt qua nhiều tầng bộ nhớ.

* Deliverable: Agent hoàn chỉnh với full memory stack.
* Benchmark Report: So sánh hiệu năng giữa Agent có bộ nhớ và không có bộ nhớ trên 10 hội thoại đa lượt (multi-turn).

   
------------------------------
## 🛠️ Các bước thực hành chi tiết

### 1. Triển khai 4 Memory Backends

* Short-term: ConversationBufferMemory (Lưu ngữ cảnh tức thời).
* Long-term: Redis (Lưu sở thích, profile người dùng lâu dài).
* Episodic: JSON Log (Lưu lại các trải nghiệm/sự kiện cụ thể trong quá khứ).
* Semantic: ChromaDB (Tìm kiếm kiến thức dựa trên ý nghĩa ngữ nghĩa).

### 2. Xây dựng Memory Router
Thiết kế logic để Agent chọn loại bộ nhớ phù hợp dựa trên Query Intent:

* User Preference (Sở thích) vs. Factual Recall (Sự thật) vs. Experience Recall (Kinh nghiệm).

### 3. Quản lý Context Window

* Auto-trim: Tự động cắt tỉa khi hội thoại gần đạt giới hạn Token.
* Priority-based Eviction: Xóa bộ nhớ dựa trên phân cấp 4 tầng ưu tiên.

### 4. Benchmark & Báo cáo
So sánh trên 10 cuộc hội thoại multi-turn để đo lường:

* Response Relevance: Tỉ lệ phản hồi đúng trọng tâm.
* Context Utilization: Hiệu quả sử dụng ngữ cảnh.
* Token Efficiency: Tối ưu hóa lượng token tiêu thụ.
* Output: GitHub repo + Bảng phân tích Memory Hit Rate và Token Budget Breakdown.
