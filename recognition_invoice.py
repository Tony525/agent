#發票辨識服務 - 網頁版本
#直接調用 AWS Bedrock，從 .env 讀取憑證
import logging
import asyncio
import json
import re
import base64
from pathlib import Path
from typing import List, Dict, Any

import boto3
from botocore.config import Config
from dotenv import load_dotenv
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

# 發票辨識 Prompt 創建函數將在下方定義

# 設置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# 初始化 FastAPI
app = FastAPI(title="發票辨識系統")

# 掛載靜態文件目錄
template_dir = Path(__file__).parent / "template"
app.mount("/static", StaticFiles(directory=str(template_dir)), name="static")

# 載入環境變數
load_dotenv()


# 全局異常處理器
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """捕獲所有未處理的異常並返回 JSON 格式"""
    logger.error(f"全局異常捕獲: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"Internal server error: {str(exc)}",
            "type": type(exc).__name__
        }
    )


class RecognizedData(BaseModel):
    """發票辨識請求資料模型"""
    timestamp: float
    filename: str
    username: str
    path: str
    data: List[str]  # Base64 編碼的檔案資料列表

    @field_validator('timestamp')
    def timestamp_must_not_be_empty(cls, v):
        if v is None or v == '':
            raise ValueError('timestamp cannot be empty')
        return v

    @field_validator('filename')
    def filename_must_not_be_empty(cls, v):
        if not v or v.strip() == '':
            raise ValueError('filename cannot be empty')
        return v


def initialize_aws_client():
    """初始化 AWS Bedrock 客戶端"""
    aws_access_key = os.getenv('AWS_ACCESS_KEY_ID', '')
    aws_secret_key = os.getenv('AWS_SECRET_ACCESS_KEY', '')
    region_name = os.getenv('AWS_REGION', '')
    model_id = os.getenv('AWS_MODEL_ID', '')

    if not all([aws_access_key, aws_secret_key, region_name, model_id]):
        raise ValueError("缺少必要的 AWS 環境變數設定")

    logger.info(f"AWS Model ID: {model_id}")
    logger.info(f"AWS Region: {region_name}")

    # 設定較長的超時時間和重試機制
    config = Config(
        connect_timeout=60 * 3,
        read_timeout=60 * 3,
        retries={
            'max_attempts': 3,
            'mode': 'standard'
        }
    )

    client = boto3.client(
        'bedrock-runtime',
        aws_access_key_id=aws_access_key,
        aws_secret_access_key=aws_secret_key,
        region_name=region_name,
        config=config
    )

    return client, model_id




def safe_json_loads(raw: str):
    """
    安全載入 JSON：
    - 自動去掉外層多餘的引號
    - 移除 markdown ```json 與 ```
    - 去掉前後空白
    """
    if not raw:
        raise ValueError("輸入為空字串")

    # 去掉前後引號
    if (raw.startswith("'") and raw.endswith("'")) or (raw.startswith('"') and raw.endswith('"')):
        raw = raw[1:-1]

    # 移除 markdown 包裝
    raw = re.sub(r"^```json\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"```$", "", raw.strip())

    return json.loads(raw)


def create_invoice_prompt(file_name: str, file_path: str = "") -> str:
        r"""
        創建發票辨識的提示文本。

        :param file_name: str，發票文件名。
        :param file_path: str，發票文件路徑（可選）。
        :return: str，生成的提示文本。
        """

        prompt = f"""請仔細分析這張發票/收據圖片並提取所有資訊。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 您的任務
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

您是一位專業的 AI 文件辨識機器人，專門處理發票、單據、收據等文件（Images 或 PDF）。

🔍 影像處理能力：
您可以對影像進行預處理以提高辨識率，包括：調整對比度和亮度、翻轉、去噪、二值化、銳化、形態學操作、去除背景干擾、邊緣檢測、校正傾斜或扭曲、多尺度分析、自適應閾值、文字特徵修正等。
對於小字，請放大文字區域進行逐層分析，確保所有大小的文字都能被正確識別。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 辨識規則 (請仔細遵守)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【發票類型判斷】
1. 發票號碼為「2個英文字母 + 8個數字」(如 AB12345678) 且文件標示為統一發票/電子發票證明聯/收銀機統一發票 → 發票類型為「發票」
2. 其他情況 → 發票類型為「收據」

【公司名稱與統編對照表】
以下統編與公司名稱若能配對，請填入對應值：
- 22099907: 中強光電股份有限公司、Coretronic Corporation
- 25196570: 中光電智能雲服股份有限公司、coretronic intelligent cloud service corporation
- 90872527: 中光電智能物流股份有限公司、Coretronic Intelligent Robotics Corporation
- 90414591: 奧圖碼股份有限公司、Optoma Corporation

【統一編號說明】
- 台灣：8位數字
- 歐盟：VAT Number
- 美國：EIN 或 TIN
- 日本：Corporate Number (法人番号)

【金額計算公式】(當某些欄位缺失時使用)
- 稅額 = 總計 - 銷售額合計
- 總計 = 銷售額合計 + 稅額
- 銷售額合計 = 總計 - 稅額

【重要辨識提示】
✅ 總計：通常是發票上字體最大、最醒目的金額，常見於發票底部或右下角，前面會標註「總計」、「Total」、「Grand Total」等
✅ 銷售額合計：通常標註為「合計」、「小計」、「銷售額」、「Subtotal」等，金額會小於總計（因未含稅額）
✅ 幣別：若看到 NT$、NTD、新台幣 → 統一回應 TWD；若只有 $ 符號且為繁體中文發票 → 預設 TWD
✅ 所有金額必須移除逗號和貨幣符號，只保留純數字（例：NT$123,456 → 123456）

【品項處理】
- 品項可能在：備註、明細、銷貨明細、收費項目、繳費明細等區域
- 每個品項應包含：名稱、單價、數量
- 若無數量資訊，預設為 1

【特殊情況】
- 若買方/賣方名稱看起來是數字，請判斷是否為統編，若是則填入統編欄位並重新查找名稱
- 收據的買方名稱可能為：抬頭、繳款單位、扣繳單位、繳款人
- 熱感紙發票（有2個QR code）的最上方通常為賣方名稱
- 簡體字請轉換為繁體字

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📝 欄位說明與辨識重點
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 發票名稱：{file_name}（包括副檔名）
2. 發票類型：發票 或 收據（依據發票號碼格式判斷）
3. 發票號碼：2英文+8數字（如 AB12345678），移除特殊符號如 "-"，若無則留空
4. 日期：以西元 YYYY-MM-DD 格式輸出（如 2024-12-25）
5. 買方名稱：買受人或買方的公司名稱，參考對照表
6. 買方統編：8位數字，可能標示為「買方統編」、「客統編」、「用戶統一編號」等
7. 賣方名稱：可能在最上方、公司章或營業人蓋用統一發票專用章中，參考對照表
8. 賣方統編：8位數字，可能在公司章或營業人資訊中
9. 品項：購買項目的詳細清單，每項包含名稱、單價、數量
10. 銷售額合計：不含稅的金額合計，純數字（如 123000）
11. 稅率：應稅、免稅 或 零稅（若稅額>0則為應稅）
12. 稅額：營業稅金額，純數字（如 456），若無則為 0
13. 總計：⚠️ 含稅的總金額，純數字（如 123456），通常 ≥ 銷售額合計
14. 幣別：⚠️ 標準3字母代碼（TWD、USD、EUR、JPY、HKD、CNY、SGD等）

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ 必須使用以下 exact 的繁體中文欄位名稱回傳 JSON
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{{
  "發票名稱": "{file_name}",
  "發票類型": "發票或收據",
  "發票號碼": "AB12345678",
  "日期": "YYYY-MM-DD",
  "買方名稱": "公司名稱",
  "買方統編": "12345678",
  "賣方名稱": "公司名稱",
  "賣方統編": "87654321",
  "品項": [
    {{
      "名稱": "品項名稱",
      "單價": 100,
      "數量": 2
    }}
  ],
  "銷售額合計": 12300,
  "稅率": "應稅",
  "稅額": 615,
  "總計": 12915,
  "幣別": "TWD"
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ 嚴格要求（最重要）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 必須使用上述精確的繁體中文欄位名稱
2. 絕對不可使用英文欄位名稱
3. 金額必須是純數字，無逗點、無貨幣符號
4. 日期格式必須為 YYYY-MM-DD
5. 幣別必須使用標準3字母代碼（TWD、USD等）
6. 回傳純 JSON，無任何額外文字或說明
7. 若不確定或找不到資訊，請留空白字串 "" 或空陣列 []，不要亂填
8. 品項結構必須是物件陣列，包含「名稱」、「單價」、「數量」三個欄位
9. 特別注意「銷售額合計」、「總計」、「幣別」這三個欄位的正確性

現在請開始辨識這張發票，並以純 JSON 格式回應，不要有任何額外的文字。"""

        return prompt


async def recognize_invoice_with_bedrock(
    image_data_list: List[str],
    filename: str,
    file_path: str
) -> Dict[str, Any]:
    """
    使用 AWS Bedrock 辨識發票

    :param image_data_list: Base64 編碼的檔案資料列表
    :param filename: 檔案名稱
    :param file_path: 檔案路徑
    :return: 辨識結果
    """
    client, model_id = initialize_aws_client()

    # 創建 prompt
    prompt = create_invoice_prompt(filename, file_path)

    # 判斷檔案類型
    file_ext = Path(filename).suffix.lower()
    is_pdf = file_ext == '.pdf'

    # 構建 content items
    content_items = []

    if is_pdf:
        # PDF 使用 document type
        for image_data in image_data_list:
            content_items.append({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": image_data
                }
            })
    else:
        # 圖片使用 image type
        # 根據副檔名判斷 media_type
        if file_ext in ['.jpg', '.jpeg']:
            media_type = "image/jpeg"
        elif file_ext == '.png':
            media_type = "image/png"
        else:
            media_type = "image/png"  # 預設

        for image_data in image_data_list:
            content_items.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": image_data
                }
            })

    # 添加 text prompt
    content_items.append({
        "type": "text",
        "text": prompt
    })

    # 構建請求 body
    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 4096,
        "temperature": 0.5,
        "messages": [{
            "role": "user",
            "content": content_items
        }]
    }

    # 調用 Bedrock API
    logger.info(f"正在辨識檔案: {filename}")

    try:
        response = await asyncio.to_thread(
            client.invoke_model,
            modelId=model_id,
            contentType='application/json',
            accept='application/json',
            body=json.dumps(request_body)
        )

        result = json.loads(response['body'].read().decode('utf-8'))
        logger.info(f"✅ 辨識成功: {filename}")

        return result

    except Exception as e:
        logger.error(f"❌ 辨識失敗: {filename} - {e}")
        raise HTTPException(status_code=500, detail=f"Invoice recognition failed: {str(e)}")


def parse_invoice_content(response_text: str) -> Dict[str, Any]:
    """
    解析 AWS Bedrock 回應的發票內容
    使用多層級策略確保穩定性
    """
    # 方法1: safe_json_loads
    try:
        invoice_data = safe_json_loads(response_text)
        logger.info("✅ 使用 safe_json_loads 成功解析")
        return invoice_data
    except Exception as e1:
        logger.warning(f"方法1 (safe_json_loads) 失敗: {e1}")

    # 方法2: 直接解析
    try:
        invoice_data = json.loads(response_text)
        logger.info("✅ 使用 json.loads 成功解析")
        return invoice_data
    except json.JSONDecodeError as e2:
        logger.warning(f"方法2 (json.loads) 失敗: {e2}")

    # 方法3: Regex 提取 JSON 物件
    try:
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_text, re.DOTALL)

        if json_match:
            json_str = json_match.group(0)
            invoice_data = safe_json_loads(json_str)
            logger.info("✅ Regex 提取後解析成功")
            return invoice_data
    except Exception as e3:
        logger.warning(f"方法3 (Regex 提取) 失敗: {e3}")

    # 方法4: 手動尋找大括號
    try:
        first_brace = response_text.find('{')
        last_brace = response_text.rfind('}')

        if first_brace != -1 and last_brace != -1:
            json_str = response_text[first_brace:last_brace+1]
            invoice_data = safe_json_loads(json_str)
            logger.info("✅ 手動提取後解析成功")
            return invoice_data
    except Exception as e4:
        logger.warning(f"方法4 (手動提取) 失敗: {e4}")

    # 所有方法都失敗
    raise ValueError(f"無法解析 JSON 內容，前 200 字元: {response_text[:200]}")


@app.get("/")
async def read_root():
    """根路由"""
    return {
        "message": "發票辨識系統 API",
        "version": "1.0.0",
        "endpoints": {
            "/upload-invoice": "發票上傳網頁",
            "/recognize": "發票辨識 API (POST)"
        }
    }


@app.get("/upload-invoice")
async def get_upload_page():
    """提供發票上傳辨識網頁"""
    template_path = Path(__file__).parent / "template" / "upload_invoice.html"

    if not template_path.exists():
        raise HTTPException(status_code=404, detail="Upload page not found")

    return FileResponse(template_path)


@app.post("/recognize")
async def recognize_invoices(request: Request):
    """
    發票辨識 API
    接收 Base64 編碼的檔案，返回辨識結果
    """
    try:
        logger.info("=" * 60)
        logger.info("收到辨識請求")

        # 解析請求內容
        body = await request.json()
        logger.info(f"收到 {len(body) if isinstance(body, list) else 1} 個檔案")

        if not isinstance(body, list):
            body = [body]

        # 驗證資料
        recognized_data_list = []
        for idx, item in enumerate(body):
            try:
                data = RecognizedData.parse_obj(item)
                recognized_data_list.append(data)
                logger.info(f"檔案 {idx+1}: {data.filename}")
            except Exception as e:
                logger.error(f"資料驗證失敗 (檔案 {idx+1}): {e}")
                raise HTTPException(status_code=422, detail=f"Invalid data format: {str(e)}")

        if not recognized_data_list:
            raise HTTPException(status_code=400, detail="No data provided")

        # 並行辨識所有檔案
        logger.info("開始辨識...")
        tasks = [
            recognize_invoice_with_bedrock(data.data, data.filename, data.path)
            for data in recognized_data_list
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 處理結果
        success_results = []
        error_results = []

        for idx, result in enumerate(results):
            data = recognized_data_list[idx]

            if isinstance(result, Exception):
                # 辨識失敗
                logger.error(f"辨識失敗: {data.filename} - {result}")
                error_results.append({
                    "status": "recognition failed",
                    "filename": data.filename,
                    "timestamp": data.timestamp,
                    "path": data.path,
                    "error": str(result)
                })
            else:
                # 辨識成功
                try:
                    content = result.get('content', [])
                    response_text = content[0].get('text', '') if content else ''

                    # 解析發票內容
                    invoice_data = parse_invoice_content(response_text)

                    success_results.append({
                        "status": "recognition success",
                        "filename": data.filename,
                        "timestamp": data.timestamp,
                        "path": data.path,
                        "data": {
                            "type": result.get('type', ''),
                            "role": result.get('role', ''),
                            "model": result.get('model', ''),
                            "content": [{
                                "type": "text",
                                "text": json.dumps(invoice_data, ensure_ascii=False)
                            }],
                            "usage": result.get('usage', {})
                        }
                    })

                except Exception as e:
                    logger.error(f"解析發票內容失敗: {data.filename} - {e}")
                    error_results.append({
                        "status": "parsing failed",
                        "filename": data.filename,
                        "timestamp": data.timestamp,
                        "path": data.path,
                        "error": f"Failed to parse invoice content: {str(e)}"
                    })

        logger.info(f"辨識完成: 成功 {len(success_results)} 個, 失敗 {len(error_results)} 個")
        logger.info("=" * 60)

        return [success_results, error_results]

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"辨識過程發生錯誤: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Recognition error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    # 啟動服務
    logger.info("=" * 80)
    logger.info("發票辨識服務啟動中...")
    logger.info("網頁介面: http://localhost:8080/upload-invoice")
    logger.info("API 文件: http://localhost:8080/docs")
    logger.info("=" * 80)

    uvicorn.run(app, host="0.0.0.0", port=8080)


