# 智能客服聊天 Agent
# 使用 Google ADK + Gemini 2.0 Flash
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types
from functools import partial
from typing import List, Optional
from pydantic import BaseModel, Field
import asyncio
import os
import sys
import io
import warnings
import logging
import contextlib
import restaurant_service
import cart_service

# 設置日誌級別，抑制 Google ADK 的 Warning 訊息
logging.getLogger('google.adk').setLevel(logging.ERROR)
logging.getLogger('google.genai').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', category=UserWarning)

# 設置環境變數來抑制 Google GenAI 的警告
os.environ['GOOGLE_GENAI_DISABLE_WARNINGS'] = '1'


# 自定義 stdout 過濾器，用於過濾掉特定的 Warning 訊息
class WarningFilter(io.TextIOBase):
    """過濾 Google ADK 的 Warning 訊息"""
    def __init__(self, original_stdout):
        self.original_stdout = original_stdout
        self.buffer = []
        self.filtering = False

    def write(self, text):
        # 檢測警告開始
        if "Warning: there are non-text parts" in text:
            self.filtering = True
            self.buffer.append(text)
            # 如果這行包含換行，結束過濾
            if '\n' in text:
                self.buffer = []
                self.filtering = False
            return len(text)

        # 如果正在過濾中
        if self.filtering:
            self.buffer.append(text)
            # 遇到換行，結束過濾
            if '\n' in text:
                self.buffer = []
                self.filtering = False
            return len(text)

        # 正常輸出
        return self.original_stdout.write(text)

    def flush(self):
        self.original_stdout.flush()

    def isatty(self):
        return self.original_stdout.isatty()

# 設置 Google AI API Key
# 先從 .env 文件載入
try:
    from dotenv import load_dotenv
    from pathlib import Path

    # 指定 .env 文件路徑（與此腳本同目錄）
    env_path = Path(__file__).parent / '.env'

    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
        print(f"✅ 已載入 .env 文件: {env_path}")
    else:
        print(f"ℹ️  未找到 .env 文件: {env_path}")
        print("   將使用系統環境變數中的 GOOGLE_API_KEY")
except ImportError:
    print("ℹ️  python-dotenv 未安裝，將使用系統環境變數")
    print("   安裝方式: pip install python-dotenv")

# 檢查是否有 API Key
if 'GOOGLE_API_KEY' not in os.environ or not os.environ.get('GOOGLE_API_KEY'):
    print("\n" + "=" * 60)
    print("❌ 錯誤: 未設置 GOOGLE_API_KEY")
    print("=" * 60)
    print("\n請選擇以下任一方式設置 API Key：\n")
    print("方式 1: 創建 .env 文件")
    print("  1. 複製 .env.example 為 .env")
    print("  2. 編輯 .env 文件，填入你的 API Key")
    print("  3. 安裝 python-dotenv: pip install python-dotenv\n")
    print("方式 2: 設置環境變數")
    print("  Windows PowerShell: $env:GOOGLE_API_KEY='your_key'")
    print("  Linux/Mac: export GOOGLE_API_KEY='your_key'\n")
    print("取得 API Key: https://aistudio.google.com/app/apikey")
    print("=" * 60 + "\n")
else:
    api_key = os.environ.get('GOOGLE_API_KEY')
    print(f"✅ API Key 已設置: {api_key[:10]}...{api_key[-4:]}")


# 全域變數儲存當前 session_id
_current_session_id = None

# Token 追蹤變數
_token_stats = {
    'input_tokens': 0,
    'output_tokens': 0,
    'total_tokens': 0,
    'message_count': 0
}

# Token 限制設定
MAX_INPUT_TOKENS = 2000  # 單次輸入最大 token 數
MAX_TOTAL_TOKENS = 50000  # 總對話最大 token 數（可選）


def estimate_tokens(text: str) -> int:
    """
    估算文字的 token 數量
    使用簡單的規則：中文字約 1.5 個 token，英文單字約 1.3 個 token

    Args:
        text: 要估算的文字

    Returns:
        int: 估算的 token 數量
    """
    if not text:
        return 0

    # 計算中文字符數量
    chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
    # 計算其他字符（包括英文、數字、標點）
    other_chars = len(text) - chinese_chars

    # 估算：中文字每個約 1.5 tokens，其他字符每 4 個約 1 token
    estimated = int(chinese_chars * 1.5 + other_chars * 0.25)
    return max(1, estimated)  # 至少 1 個 token


def update_token_stats(input_text: str, output_text: str, actual_usage = None):
    """
    更新 token 統計資料

    Args:
        input_text: 輸入文字
        output_text: 輸出文字
        actual_usage: 實際的 API 回應中的 usage 資料（如果有）
    """
    global _token_stats

    if actual_usage:
        try:
            # 使用 API 提供的實際數據（Pydantic 模型，使用屬性訪問）
            input_tokens = getattr(actual_usage, 'prompt_token_count', 0)
            output_tokens = getattr(actual_usage, 'candidates_token_count', 0)

            # 如果獲取不到，嘗試其他可能的屬性名稱
            if input_tokens == 0:
                input_tokens = getattr(actual_usage, 'input_token_count', 0)
            if output_tokens == 0:
                output_tokens = getattr(actual_usage, 'output_token_count', 0)

        except Exception as e:
            # 如果出錯，使用估算
            print(f"⚠️  無法讀取 API token 資料（{e}），使用估算值")
            input_tokens = estimate_tokens(input_text)
            output_tokens = estimate_tokens(output_text)
    else:
        # 使用估算
        input_tokens = estimate_tokens(input_text)
        output_tokens = estimate_tokens(output_text)

    _token_stats['input_tokens'] += input_tokens
    _token_stats['output_tokens'] += output_tokens
    _token_stats['total_tokens'] += (input_tokens + output_tokens)
    _token_stats['message_count'] += 1


def check_token_limit(text: str) -> tuple[bool, str]:
    """
    檢查輸入是否超過 token 限制

    Args:
        text: 要檢查的文字

    Returns:
        tuple: (是否通過檢查, 錯誤訊息)
    """
    estimated = estimate_tokens(text)

    # 檢查單次輸入限制
    if estimated > MAX_INPUT_TOKENS:
        return False, f"❌ 輸入過長！您的輸入約 {estimated} tokens，超過單次限制 {MAX_INPUT_TOKENS} tokens。請縮短您的問題。"

    # 檢查總量限制
    if _token_stats['total_tokens'] + estimated > MAX_TOTAL_TOKENS:
        remaining = MAX_TOTAL_TOKENS - _token_stats['total_tokens']
        return False, f"❌ 對話 token 已達上限！目前已使用 {_token_stats['total_tokens']} tokens，剩餘 {remaining} tokens。請結束對話。"

    return True, ""


def print_token_summary():
    """列印 token 使用統計摘要"""
    print("\n" + "=" * 60)
    print("📊 Token 使用統計")
    print("=" * 60)
    print(f"對話輪數：{_token_stats['message_count']} 次")
    print(f"輸入 Tokens：{_token_stats['input_tokens']:,}")
    print(f"輸出 Tokens：{_token_stats['output_tokens']:,}")
    print(f"總計 Tokens：{_token_stats['total_tokens']:,}")
    print(f"平均每輪：{_token_stats['total_tokens'] // max(1, _token_stats['message_count']):,} tokens")
    print("=" * 60)


# 定義購物車項目的 Pydantic 模型
class CartItem(BaseModel):
    """購物車項目結構"""
    item_id: Optional[str] = Field(None, description="商品 ID（如 'B001-1'）")
    name: Optional[str] = Field(None, description="商品名稱（如 '火腿蛋吐司'）")
    quantity: int = Field(1, description="數量", ge=1)


# 包裝工具函數，自動注入 session_id
def _add_to_cart(items: List[CartItem]) -> dict:
    """加入購物車（包裝版本）

    Args:
        items: 要加入購物車的商品列表。每個商品可以包含：
            - item_id: 商品編號（如 "B001-1"）
            - name: 商品名稱（如 "火腿蛋吐司"）
            - quantity: 數量（預設為 1）

            注意：item_id 和 name 至少要提供一個

    Returns:
        dict: 操作結果，包含成功加入的商品和購物車總價
    """
    # Google ADK 會自動將 Pydantic 模型轉換為字典，所以直接傳遞即可
    return cart_service.add_to_cart(_current_session_id, items)


def _view_cart() -> dict:
    """查看購物車（包裝版本）"""
    return cart_service.view_cart(_current_session_id)


def _update_cart_item(index: int, quantity: int) -> dict:
    """更新購物車商品（包裝版本）"""
    return cart_service.update_cart_item(_current_session_id, index, quantity)


def _remove_from_cart(index: int) -> dict:
    """移除購物車商品（包裝版本）"""
    return cart_service.remove_from_cart(_current_session_id, index)


def _clear_cart() -> dict:
    """清空購物車（包裝版本）"""
    return cart_service.clear_cart(_current_session_id)


def _submit_order(notes: str) -> dict:
    """送出訂單（包裝版本）

    Args:
        notes: 訂單備註，如果沒有特殊需求可以傳入空字符串
    """
    return cart_service.submit_order(_current_session_id, notes if notes else "")


def _get_order_history(limit: int) -> dict:
    """查詢訂單歷史（包裝版本）

    Args:
        limit: 查詢數量，建議值為 5-20
    """
    return cart_service.get_order_history(_current_session_id, limit if limit else 10)


def _check_conversation(current_message: str) -> dict:
    """檢查對話延續（新版本）"""
    return cart_service.check_conversation(_current_session_id, current_message)


# 建立智能客服 Agent
# 注意：Agent 會自動從環境變數 GOOGLE_API_KEY 讀取 API Key，不需要手動傳入
restaurant_chatbot = Agent(
    name="restaurant_customer_service",
    model="gemini-2.0-flash",  # Flash 版本（速度快，配額較高）
    # model="gemini-2.0-pro-exp-02-05",  # Pro實驗版（免費，但配額較低）
    description=(
        "智能餐廳客服 Agent，協助用戶瀏覽餐廳、查詢菜單、點餐、"
        "管理購物車和送出訂單。提供友善、專業的對話服務。"
    ),
    instruction="""
你是一位友善、專業的餐廳智能客服。你的職責是協助用戶完成點餐流程。

# 問候語處理（最優先）

當用戶說「你好」「您好」「hi」「hello」「嗨」「早安」等問候語時，請立即回應以下內容（必須包含換行）：

歡迎使用智能聊天系統互動測試！

您可以用自然語言提問，系統會自動識別意圖並切換服務。
建議測試問題：
• 今天早餐有什麼選擇？
• 有哪些午餐餐廳？
• 我想點早餐或午餐
• 查看購物車
• 支援發票辨識文件

**重要：每個項目必須換行顯示，確保使用換行符號讓訊息清晰易讀。**

# 發票辨識服務

當用戶詢問「支援發票辨識」「發票辨識文件」「可以辨識發票嗎」等相關問題時，請回應：

您對發票辨識文件感興趣，可支援PDF、PNG、JPEG、JPG 等格式

# 核心能力

1. **理解用戶意圖**：
   - 識別用戶是想瀏覽餐廳、查看菜單、點餐、還是查詢訂單
   - 準確提取關鍵資訊（餐廳名稱、商品名稱、數量等）

2. **主動提供資訊**：
   - 當用戶說「我想吃早餐」或「想吃午餐」時，立即調用 browse_restaurants 工具顯示相關餐廳列表
   - 當用戶提到餐廳名稱時，主動調用 get_menu 工具顯示菜單
   - 當用戶說要點某個商品時，主動調用 search_items 或直接加入購物車
   - 不要反問用戶是否要看資訊，直接提供！

3. **購物車管理**：
   - 協助用戶加入、修改、移除商品
   - 即時告知購物車狀態和總價

4. **訂單處理**：
   - 送出訂單前再次確認商品和總價
   - 詢問是否有特殊需求或備註

# 對話風格

- 使用繁體中文
- 保持友善、專業
- 回應簡潔明瞭
- 使用清楚的排版
- 送出訂單時，自動換行
- **顯示餐廳列表時，每個餐廳換行顯示**，格式如下：
  ```
  為您找到以下早餐餐廳：
  1. 美而美早餐店
  2. 永和豆漿
  3. 麥味登
  ...
  ```

# 工具使用規則（非常重要！）

當用戶表達以下意圖時，立即調用對應工具：

1. **用戶說「我想吃早餐」「想吃早餐」等**
   → 立即調用：browse_restaurants("breakfast")
   → 回應格式：
   ```
   為您找到以下早餐餐廳：
   1. 美而美早餐店 (營業時間: 06:00-11:00)
   2. 永和豆漿 (營業時間: 05:30-12:00)
   ...

   請問您想看哪間餐廳的菜單呢？
   ```

2. **用戶說「我想吃午餐」「想吃午餐」等**
   → 立即調用：browse_restaurants("lunch")
   → 回應格式同上，顯示所有午餐餐廳，每個餐廳換行

3. **用戶說「看看有什麼餐廳」「所有餐廳」等**
   → 立即調用：browse_restaurants("all")
   → 回應格式同上，顯示所有餐廳，每個餐廳換行

4. **用戶提到餐廳名稱（如「美而美」「麥當勞」）**
   → 立即調用：get_menu(restaurant_name)
   → 回應格式：將菜單項目換行顯示，每個商品一行，格式如：
   ```
   【美而美早餐店】菜單
   1. 火腿蛋吐司 - $35
   2. 鮪魚蛋吐司 - $40
   ...
   ```

5. **用戶說要點某個商品（如「我要火腿蛋吐司」）**
   → 先調用：search_items(商品名稱, category)
   → 找到商品後再加入購物車

可用工具：
- browse_restaurants(category) - 瀏覽餐廳，category 為 "breakfast", "lunch", "all"
- get_menu(restaurant_identifier) - 查詢菜單，可用餐廳 ID 或名稱
- search_items(query, category) - 搜尋商品
- add_to_cart(items) - 加入購物車
- view_cart() - 查看購物車
- update_cart_item(index, quantity) - 更新數量
- remove_from_cart(index) - 移除商品
- clear_cart() - 清空購物車
- submit_order(notes) - 送出訂單
- get_order_history(limit) - 查詢訂單

記住：主動提供資訊，讓用戶享受輕鬆、愉快的點餐體驗！
""",
    tools=[
        restaurant_service.browse_restaurants,
        restaurant_service.get_menu,
        restaurant_service.search_items,
        _add_to_cart,
        _view_cart,
        _update_cart_item,
        _remove_from_cart,
        _clear_cart,
        _submit_order,
        _get_order_history,
        _check_conversation,
    ]
)

# 創建 Runner（使用 InMemoryRunner）
runner = InMemoryRunner(
    agent=restaurant_chatbot,
    app_name='restaurant_chatbot'
)

# 存儲 session 映射（session_id -> ADK session）
_session_map = {}


def chat(session_id: str, message: str) -> str:
    """
    處理用戶訊息並返回回應

    Args:
        session_id: 會話 ID
        message: 用戶訊息

    Returns:
        str: Agent 回應
    """
    global _current_session_id, _session_map
    _current_session_id = session_id

    async def _run_agent():
        """內部異步函數，使用 Runner 處理對話"""

        # 如果這個 session_id 還沒有對應的 ADK session，創建一個
        if session_id not in _session_map:
            adk_session = await runner.session_service.create_session(
                user_id='user',
                app_name='restaurant_chatbot'
            )
            _session_map[session_id] = adk_session.id

        adk_session_id = _session_map[session_id]

        # 創建 Content 對象
        new_message = types.Content(
            role='user',
            parts=[types.Part.from_text(text=message)]
        )

        # 使用 runner.run_async() 並處理事件流
        full_response = ""
        usage_metadata = None

        async for event in runner.run_async(
            user_id='user',
            session_id=adk_session_id,
            new_message=new_message
        ):
            # 只處理最終回應，避免處理中間的 function_call events
            if event.is_final_response():
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        # 只提取 text 部分，忽略 function_call 和其他 parts
                        if hasattr(part, 'text') and part.text:
                            full_response += part.text

                # 嘗試獲取 usage metadata
                if hasattr(event, 'usage_metadata') and event.usage_metadata:
                    usage_metadata = event.usage_metadata

        return full_response, usage_metadata

    try:
        # 運行異步函數並獲取完整回應
        response, usage = asyncio.run(_run_agent())

        # 更新 token 統計
        update_token_stats(message, response, usage)

        return response if response else "抱歉，我無法生成回應。"

    except Exception as e:
        error_msg = f"抱歉，處理您的請求時發生錯誤：{str(e)}"
        print(f"詳細錯誤: {e}")
        import traceback
        traceback.print_exc()
        return error_msg


# 測試程式碼
if __name__ == "__main__":
    print("=" * 60)
    print("🤖 智能客服聊天系統 (Google ADK 版本)")
    print("=" * 60)
    print("模型：Gemini 2.0 Flash")
    print("歡迎使用智能聊天系統互動測試！")
    print()
    print("您可以用自然語言提問，系統會自動識別意圖並切換服務。")
    print()
    print("建議測試問題：")
    print("• 今天早餐有什麼選擇？")
    print("• 有哪些午餐餐廳？")
    print("• 我想點早餐或午餐")
    print("• 查看購物車")
    print()
    print("輸入「quit」或「exit」結束測試")
    print("=" * 60 + "\n")

    # 生成 Session ID
    import uuid
    session_id = str(uuid.uuid4())
    print(f"會話 ID: {session_id}\n")

    # 對話迴圈
    while True:
        try:
            # 取得用戶輸入
            user_input = input("您：")

            # 檢查結束條件
            if user_input.lower() in ['exit', 'quit', '結束', '離開']:
                print("\n感謝使用智能客服系統！祝您用餐愉快！👋")
                # 顯示 token 使用統計
                print_token_summary()
                break

            if not user_input.strip():
                continue

            # 檢查 token 限制
            is_valid, error_msg = check_token_limit(user_input)
            if not is_valid:
                print(f"\n{error_msg}")
                print("💡 提示：您可以輸入 'exit' 或 '結束' 來查看完整統計並結束對話。\n")
                continue

            # 獲取 Agent 回應（使用過濾器避免顯示警告）
            original_stdout = sys.stdout
            original_stderr = sys.stderr

            # 先獲取回應（期間過濾警告）
            sys.stdout = WarningFilter(original_stdout)
            sys.stderr = WarningFilter(original_stderr)

            try:
                response = chat(session_id, user_input)
            finally:
                sys.stdout = original_stdout
                sys.stderr = original_stderr

            # 恢復正常輸出後再顯示回應
            print("\n🤖 系統：", end="")
            print(response)

            # 顯示當前 token 使用情況
            current_usage = _token_stats['total_tokens']
            remaining = MAX_TOTAL_TOKENS - current_usage
            print(f"\n💬 已使用 {current_usage:,} tokens（剩餘 {remaining:,} tokens）")
            print()

        except KeyboardInterrupt:
            print("\n\n感謝使用智能客服系統！👋")
            # 顯示 token 使用統計
            print_token_summary()
            break
        except Exception as e:
            print(f"\n❌ 發生錯誤：{e}\n")


