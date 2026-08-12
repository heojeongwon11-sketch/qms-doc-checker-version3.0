import io
import re
import os
from typing import Any, Dict, List
import easyocr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import openpyxl
import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

# EasyOCR 엔진 로드 (PyTorch)
print("[System] EasyOCR 엔진 로드 중...")
reader = None
ocr_load_error = None
try:
  reader = easyocr.Reader(['ko', 'en'], gpu=False)
  print("[System] EasyOCR 로드 완료.")
except Exception as e:
  ocr_load_error = str(e)
  print(f"[Warning] EasyOCR 로드 실패: {e}")
  print("[Warning] 이 경우 이미지/스캔 PDF 인식이 항상 0건으로 반환됩니다.")
  print("[Warning] torch/easyocr 설치 상태와 최초 실행 시 모델 다운로드(인터넷 필요, ~/.EasyOCR 캐시)를 확인하세요.")

app = FastAPI(
    title="QMS Common Document Schema Parser API", version="6.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_unit_from_str(text: str) -> str:
  unit_match = re.search(
      r'(℃|°c|degc|bar|kgf?/cm[2²]|kgf?/㎠|m[3³]/h|l/min|kgf?\.cm|sec|초|s|%|rpm|ea|mpa|v|a|hz)',
      text,
      re.I,
  )
  return unit_match.group(0) if unit_match else ''


def parse_cells_to_common_item(
    cells: List[Dict[str, Any]], page_num: int = 1
) -> Dict[str, Any]:
  """행(Row) 내부 셀 목록을 공통 문서 구조(Common Schema) 규격으로 변환"""
  texts = [c['text'].strip() for c in cells if c['text'].strip()]
  confidences = [c.get('confidence', 1.0) for c in cells if c['text'].strip()]
  avg_conf = sum(confidences) / len(confidences) if confidences else 1.0

  if not texts:
    return None

  # 헤더 행 무시
  first_concat = ''.join(texts).replace(' ', '')
  if re.search(
      r'^(구분|no|번호|점검항목|검사항목|작업조건|규격|관리기준|공정명)',
      first_concat,
      re.I,
  ) and len(texts) <= 4:
    return None

  keyword = texts[0]
  if re.match(r'^\d+$', keyword) and len(texts) > 1:
    keyword = texts[1]

  keyword = (
      re.sub(r'^[\d.\s\-_()]+', '', keyword).replace(':', '').strip()
  )

  spec = '-'
  lower, nominal, upper = '', '', ''
  unit = ''

  # 규격 및 수치 추출
  for cell_text in reversed(texts):
    if cell_text != keyword:
      found_unit = extract_unit_from_str(cell_text)
      if found_unit and not unit:
        unit = found_unit

      nums = re.findall(r'[-+]?\d*\.\d+|\d+', cell_text)
      if (
          re.search(r'[\d±~℃°bar%]', cell_text)
          or nums
          ) and spec == '-':
        spec = cell_text
        if len(nums) == 1:
          nominal = nums[0]
        elif len(nums) >= 2:
          lower = nums[0]
          upper = nums[-1]

  return {
      'keyword': keyword,
      'specification': spec,
      'lower': lower,
      'nominal': nominal,
      'upper': upper,
      'unit': unit,
      'inspection_cycle': '-',
      'source_page': page_num,
      'confidence': round(avg_conf, 4),
  }


def extract_spatial_rows_from_pil(
    pil_img: Image.Image, page_num: int = 1
) -> List[Dict[str, Any]]:
  """EasyOCR detail=1 (bbox, text, conf) 데이터를 이용한 공간 좌표 기반 행 클러스터링"""
  if not reader:
    raise RuntimeError(
        'OCR 엔진(EasyOCR)이 로드되지 않았습니다. 서버 시작 로그를 확인하세요. '
        f'(원인: {ocr_load_error})'
    )

  buf = io.BytesIO()
  pil_img.save(buf, format='PNG')
  raw_results = reader.readtext(buf.getvalue(), detail=1)

  if not raw_results:
    return []

  items = []
  for bbox, text, confidence in raw_results:
    y_center = (bbox[0][1] + bbox[2][1]) / 2.0
    x_left = bbox[0][0]
    height = abs(bbox[2][1] - bbox[0][1])

    items.append({
        'x': round(x_left, 1),
        'y': round(y_center, 1),
        'height': round(height, 1),
        'text': text.strip(),
        'confidence': float(confidence),
    })

  items.sort(key=lambda item: item['y'])

  grouped_items = []
  curr_row = []
  curr_y = None

  for item in items:
    if curr_y is None or abs(item['y'] - curr_y) < max(
        12.0, item['height'] * 0.65
    ):
      curr_row.append(item)
      curr_y = (
          item['y'] if curr_y is None else (curr_y + item['y']) / 2.0
      )
    else:
      curr_row.sort(key=lambda it: it['x'])
      parsed = parse_cells_to_common_item(curr_row, page_num)
      if parsed and parsed['keyword']:
        grouped_items.append(parsed)
      curr_row = [item]
      curr_y = item['y']

  if curr_row:
    curr_row.sort(key=lambda it: it['x'])
    parsed = parse_cells_to_common_item(curr_row, page_num)
    if parsed and parsed['keyword']:
      grouped_items.append(parsed)

  return grouped_items


def process_pdf_common(file_bytes: bytes, filename: str) -> Dict[str, Any]:
  items_output = []
  warning = None
  ocr_needed_pages: List[int] = []

  # 1. Digital PDF First (pdfplumber) - 페이지 단위로 표가 있는지 확인
  total_pages = 0
  try:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
      total_pages = len(pdf.pages)
      for idx, page in enumerate(pdf.pages):
        page_num = idx + 1
        tables = page.extract_tables()
        page_had_items = False
        if tables:
          for table in tables:
            for row in table:
              cleaned = [
                  {
                      'text': str(c).strip().replace('\n', ' '),
                      'confidence': 1.0,
                  }
                  for c in row
                  if c
              ]
              parsed = parse_cells_to_common_item(cleaned, page_num)
              if parsed and parsed['keyword']:
                items_output.append(parsed)
                page_had_items = True
        # 이 페이지에서 표를 못 찾았으면(선/경계선 없는 표, 스캔 이미지 등)
        # 문서 전체가 아니라 "이 페이지만" OCR 폴백 대상으로 표시
        if not page_had_items:
          ocr_needed_pages.append(page_num)
  except Exception as e:
    print(f'[pdfplumber Warning] {e}')
    warning = f'PDF 텍스트 레이어 분석 실패, OCR로 전체 페이지 재시도합니다: {e}'
    ocr_needed_pages = []  # 페이지 수를 모르므로 전체를 아래에서 새로 처리

  # 2. Scanned / Image 페이지 Fallback (pypdfium2 + EasyOCR detail=1)
  #    - pdfplumber가 표를 찾지 못한 "그 페이지들만" OCR로 보완
  try:
    pdf_doc = pdfium.PdfDocument(file_bytes)
    pages_to_ocr = ocr_needed_pages if total_pages else list(range(1, len(pdf_doc) + 1))
    if pages_to_ocr:
      for page_num in pages_to_ocr:
        idx = page_num - 1
        pil_img = pdf_doc[idx].render(scale=2).to_pil()
        ocr_items = extract_spatial_rows_from_pil(pil_img, page_num)
        items_output.extend(ocr_items)
  except RuntimeError as e:
    # OCR 엔진 미로드 등, OCR 자체가 불가능한 경우
    warning = str(e)
  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f'PDF processing failed: {str(e)}'
    )

  result = {
      'status': 'success',
      'file_type': 'pdf',
      'filename': filename,
      'items': items_output,
  }
  if warning:
    result['warning'] = warning
  return result


def process_image_common(file_bytes: bytes, filename: str) -> Dict[str, Any]:
  try:
    img = Image.open(io.BytesIO(file_bytes)).convert('RGB')
  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f'Image processing failed: {str(e)}'
    )

  result = {
      'status': 'success',
      'file_type': 'image',
      'filename': filename,
      'items': [],
  }
  try:
    result['items'] = extract_spatial_rows_from_pil(img, page_num=1)
  except RuntimeError as e:
    # OCR 엔진 미로드: 빈 결과를 "정상"처럼 보내지 않고 경고로 명시
    result['warning'] = str(e)
  return result


def process_excel_common(file_bytes: bytes, filename: str) -> Dict[str, Any]:
  try:
    ext = os.path.splitext(filename)[1].lower()
    items_output = []

    if ext == '.csv':
      df = pd.read_csv(io.BytesIO(file_bytes)).fillna('')
      rows = df.values.tolist()
    else:
      excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
      df = pd.read_excel(excel_file, sheet_name=0).fillna('')
      rows = df.values.tolist()

    for r in rows:
      cleaned = [
          {'text': str(c).strip(), 'confidence': 1.0} for c in r if str(c).strip()
      ]
      parsed = parse_cells_to_common_item(cleaned, page_num=1)
      if parsed and parsed['keyword']:
        items_output.append(parsed)

    return {
        'status': 'success',
        'file_type': 'excel',
        'filename': filename,
        'items': items_output,
    }
  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f'Excel processing failed: {str(e)}'
    )


@app.get('/api/health')
@app.get('/health')
async def health_check():
  return {
      'status': 'ok',
      'ocr_engine_loaded': reader is not None,
      'ocr_load_error': ocr_load_error,
  }


@app.post('/api/upload')
@app.post('/upload')
async def upload_file(
    file: UploadFile = File(...), doc_key: str = Form(default='wc')
):
  file_bytes = await file.read()
  ext = os.path.splitext(file.filename)[1].lower()

  if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
    res = process_image_common(file_bytes, file.filename)
  elif ext == '.pdf':
    res = process_pdf_common(file_bytes, file.filename)
  elif ext in ['.xlsx', '.xls', '.csv']:
    res = process_excel_common(file_bytes, file.filename)
  else:
    raise HTTPException(
        status_code=400, detail='Unsupported file format.'
    )

  res['doc_key'] = doc_key
  return res


if __name__ == '__main__':
  import uvicorn

  uvicorn.run('app:app', host='127.0.0.1', port=8000, reload=True)