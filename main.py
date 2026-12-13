# main3.py
from fastapi import FastAPI, UploadFile, File, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import highspy
import os
import glob
import io
import re
import json
import asyncio
import socket
import http.client
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import httpx

# =====================================================================
# 【核心网络修复区】
# =====================================================================
_original_connect = http.client.HTTPSConnection.connect

def _patched_connect(self):
    host_str = self.host if isinstance(self.host, str) else str(self.host, 'utf-8')
    if 'api.deepseek.com' in host_str:
        target_ip = os.environ.get("DEEPSEEK_IP", "14.29.51.120")
        self.sock = socket.create_connection((target_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(self.sock, server_hostname=host_str)
    else:
        _original_connect(self)

http.client.HTTPSConnection.connect = _patched_connect

os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
os.environ.pop('all_proxy', None)
# =====================================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
VALID_RECIPE_RE = re.compile(r'^[\w\u4e00-\u9fa5\-]+$')
INF = highspy.kHighsInf

# ================== DeepSeek 配置 ==================
# 【已移除默认预设 Key】强制用户在前端输入自己的 Key
DEFAULT_DEEPSEEK_KEY = ""
DEEPSEEK_API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
DEFAULT_DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

executor = ThreadPoolExecutor(max_workers=5)

SYSTEM_PROMPT = """你是饲料配方专家。请用最简练的语言直接回答，字数<100字。禁止用表格，只用无序列表。"""


class SolveRequest(BaseModel):
    ingredients: list
    requirements: list


class LoadRequest(BaseModel):
    recipe_name: str


class AIChatRequest(BaseModel):
    messages: list
    api_key: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = 0.1
    max_tokens: Optional[int] = 200


# ================== 工具函数 ==================
def parse_numeric(value, default=0.0):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        s = value.strip()
        if s == '' or s.lower() in ('∞', 'inf', 'infinity', 'none', '-', 'nan'):
            return default
        try:
            return float(s)
        except ValueError:
            return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_csv_with_fallback(content_bytes):
    last_err = None
    for enc in ('utf-8-sig', 'gbk', 'gb18030', 'utf-8'):
        try:
            df = pd.read_csv(io.BytesIO(content_bytes), encoding=enc)
            df.columns = df.columns.astype(str).str.strip()
            return df
        except (UnicodeDecodeError, pd.errors.ParserError) as e:
            last_err = e
            continue
    raise ValueError(f"无法解析 CSV 文件。错误：{last_err}")


def _beautify_header(writer, sheet_name, df, start_row=0):
    ws = writer.sheets[sheet_name]
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
    center_align = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style='thin'), right=Side(style='thin'),
        top=Side(style='thin'), bottom=Side(style='thin')
    )
    for col_idx in range(1, len(df.columns) + 1):
        header_cell = ws.cell(row=start_row + 1, column=col_idx)
        header_cell.font = header_font
        header_cell.fill = header_fill
        header_cell.alignment = center_align
        header_cell.border = thin_border
        for row_idx in range(start_row + 2, start_row + 2 + len(df)):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.alignment = center_align
            cell.border = thin_border


def _autosize_columns(writer, sheet_name, dfs, max_cols=20):
    ws = writer.sheets[sheet_name]
    for col_idx in range(1, max_cols + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 10
        for df in dfs:
            if col_idx <= len(df.columns):
                col_name = df.columns[col_idx - 1]
                try:
                    values_len = df[col_name].astype(str).map(len).max()
                    if not pd.isna(values_len):
                        max_len = max(max_len, int(values_len), len(str(col_name)))
                except Exception:
                    pass
        ws.column_dimensions[col_letter].width = min(max_len + 2, 50)


# ================== DeepSeek 流式调用 ==================
async def call_deepseek_stream(messages, api_key, model, temperature, max_tokens):
    if not api_key:
        yield "data: {\"error\": \"未配置 API Key，请先在对话框下方输入您的 DeepSeek API Key。\"}\n\n"
        return

    payload = {
        "model": model or DEFAULT_DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": 0.1 if temperature is None else float(temperature),
        "max_tokens": 200 if max_tokens is None else int(max_tokens),
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    timeout_config = httpx.Timeout(connect=5.0, read=None, write=5.0, pool=5.0)

    try:
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            async with client.stream("POST", DEEPSEEK_API_URL, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    await response.aread()
                    yield f"data: {json.dumps({'error': f'HTTP {response.status_code}'})}\n\n"
                    return

                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield f"data: {json.dumps({'content': content})}\n\n"
                        except json.JSONDecodeError:
                            pass
    except asyncio.CancelledError:
        pass
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


# ================== 校验 ==================
def validate_inputs(df_ing, df_req, nutrient_names):
    errors = []
    if df_ing.empty:
        errors.append("原料数据为空")
    if df_req.empty:
        errors.append("营养需求数据为空")
    if errors:
        return errors

    for col in ('原料名称', '价格', '用量下限%', '用量上限%'):
        if col not in df_ing.columns:
            errors.append(f"原料文件缺少列: {col}")
    for col in ('营养素', '下限', '上限'):
        if col not in df_req.columns:
            errors.append(f"营养文件缺少列: {col}")
    if errors:
        return errors

    names = df_ing['原料名称'].astype(str).tolist()
    if len(names) != len(set(names)):
        dups = sorted({n for n in names if names.count(n) > 1})
        errors.append(f"原料名称重复: {dups}")

    nuts = df_req['营养素'].astype(str).tolist()
    if len(nuts) != len(set(nuts)):
        dups = sorted({n for n in nuts if nuts.count(n) > 1})
        errors.append(f"营养素名称重复: {dups}")

    for i, row in df_ing.iterrows():
        name = row.get('原料名称', f'第{i + 1}行')
        lb = parse_numeric(row.get('用量下限%'), 0)
        ub = parse_numeric(row.get('用量上限%'), 100)
        price = parse_numeric(row.get('价格'), 0)
        if lb < 0:
            errors.append(f"原料 '{name}' 用量下限为负: {lb}")
        if ub > 100:
            errors.append(f"原料 '{name}' 用量上限超过 100: {ub}")
        if lb > ub + 1e-9:
            errors.append(f"原料 '{name}' 用量下限({lb})大于上限({ub})")
        if price < 0:
            errors.append(f"原料 '{name}' 价格为负: {price}")

    for i, row in df_req.iterrows():
        name = row.get('营养素', f'第{i + 1}行')
        lb = parse_numeric(row.get('下限'), 0)
        ub = parse_numeric(row.get('上限'), 1e9)
        if lb > ub + 1e-9:
            errors.append(f"营养素 '{name}' 下限({lb})大于上限({ub})")

    missing_cols = [n for n in nutrient_names if n not in df_ing.columns]
    if missing_cols:
        errors.append(f"原料文件缺少营养素列: {missing_cols}")

    return errors


# ================== 参数扫描：RHS 允许变化 ==================
def scan_rhs(h, row_idx, side, current_lo, current_hi, base_obj, base_dual,
             direction, base_basis=None, max_iters=60):
    if side == 'lower':
        current_rhs = current_lo

        def set_rhs(v):
            h.changeRowBounds(row_idx, v, current_hi)
    else:
        current_rhs = current_hi

        def set_rhs(v):
            h.changeRowBounds(row_idx, current_lo, v)

    def is_same_basis(v):
        set_rhs(v)
        if base_basis is not None:
            try:
                h.setBasis(base_basis)
            except Exception:
                pass
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return False
        try:
            new_dual = float(h.getSolution().row_dual[row_idx])
            new_obj = float(h.getInfo().objective_function_value)
        except Exception:
            return False
        delta = v - current_rhs
        expected = base_obj + base_dual * delta
        tol = 1e-6 * max(1.0, abs(base_obj))
        if abs(new_dual - base_dual) > 1e-5:
            return False
        if abs(new_obj - expected) > tol:
            return False
        return True

    init_step = max(abs(current_rhs) * 0.01, 1e-4)
    last_good = current_rhs
    step = init_step

    found = False
    probe = current_rhs
    for _ in range(45):
        probe = current_rhs + direction * step
        if not is_same_basis(probe):
            found = True
            break
        last_good = probe
        step *= 2
        if step > 1e12:
            break

    if not found:
        set_rhs(current_rhs)
        if base_basis is not None:
            try:
                h.setBasis(base_basis)
            except Exception:
                pass
        h.run()
        return INF

    lo = min(last_good, probe)
    hi = max(last_good, probe)

    for _ in range(max_iters):
        mid = (lo + hi) / 2
        same = is_same_basis(mid)
        if direction > 0:
            if same:
                lo = mid
            else:
                hi = mid
        else:
            if same:
                hi = mid
            else:
                lo = mid
        if (hi - lo) < 1e-9 * max(1.0, abs(current_rhs)):
            break

    set_rhs(current_rhs)
    if base_basis is not None:
        try:
            h.setBasis(base_basis)
        except Exception:
            pass
    h.run()

    if direction > 0:
        return max(0.0, lo - current_rhs)
    else:
        return max(0.0, current_rhs - hi)


def row_sensitivity(h, row_idx, side, bound_val, actual, base_obj, base_dual,
                    base_basis=None):
    if side == 'lower':
        is_active = abs(actual - bound_val) < 1e-5
        if is_active:
            inc = scan_rhs(h, row_idx, 'lower', bound_val, INF, base_obj, base_dual,
                           +1, base_basis)
            dec = scan_rhs(h, row_idx, 'lower', bound_val, INF, base_obj, base_dual,
                           -1, base_basis)
        else:
            inc = max(0.0, actual - bound_val)
            dec = INF
        return inc, dec
    else:
        is_active = abs(actual - bound_val) < 1e-5
        if is_active:
            inc = scan_rhs(h, row_idx, 'upper', -INF, bound_val, base_obj, base_dual,
                           +1, base_basis)
            dec = scan_rhs(h, row_idx, 'upper', -INF, bound_val, base_obj, base_dual,
                           -1, base_basis)
        else:
            inc = INF
            dec = max(0.0, bound_val - actual)
        return inc, dec


# ================== 不可行性诊断 ==================
def diagnose_infeasibility(h, ingredients, nutrient_names, ing_lb_rows, ing_ub_rows,
                           nut_lb_rows, nut_ub_rows):
    try:
        ray_status, has_ray, ray = h.getDualRay()
    except Exception as e:
        return {
            "available": False,
            "message": f"无法获取对偶射线：{e}",
            "conflicts": [],
        }

    if ray_status != highspy.HighsStatus.kOk or not has_ray or ray is None or len(ray) == 0:
        return {
            "available": False,
            "message": "求解器未返回可用的对偶射线，无法定位具体冲突约束。",
            "conflicts": [],
        }

    ray = np.asarray(ray, dtype=np.double)
    conflicts = []

    for j, nut in enumerate(nutrient_names):
        lb_r = nut_lb_rows[j]
        ub_r = nut_ub_rows[j]
        val_lb = float(ray[lb_r]) if lb_r < len(ray) else 0.0
        val_ub = float(ray[ub_r]) if ub_r < len(ray) else 0.0
        if abs(val_lb) > 1e-7:
            direction = "下限过紧" if val_lb > 0 else "下限参与冲突"
            conflicts.append({
                "类型": "营养素", "名称": nut, "约束侧": "下限",
                "射线乘子": round(val_lb, 6), "诊断": direction,
            })
        if abs(val_ub) > 1e-7:
            direction = "上限过紧" if val_ub > 0 else "上限参与冲突"
            conflicts.append({
                "类型": "营养素", "名称": nut, "约束侧": "上限",
                "射线乘子": round(val_ub, 6), "诊断": direction,
            })

    for i, ing in enumerate(ingredients):
        ub_r = ing_ub_rows[i]
        lb_r = ing_lb_rows[i]
        if ub_r is not None and ub_r < len(ray) and abs(float(ray[ub_r])) > 1e-7:
            conflicts.append({
                "类型": "原料边界", "名称": ing, "约束侧": "上限",
                "射线乘子": round(float(ray[ub_r]), 6), "诊断": "用量上限过紧",
            })
        if lb_r is not None and lb_r < len(ray) and abs(float(ray[lb_r])) > 1e-7:
            conflicts.append({
                "类型": "原料边界", "名称": ing, "约束侧": "下限",
                "射线乘子": round(float(ray[lb_r]), 6), "诊断": "用量下限过紧",
            })

    if not conflicts:
        return {
            "available": True,
            "message": "对偶射线存在，但未能匹配到当前行映射中的非零乘子。",
            "conflicts": [],
        }

    return {
        "available": True,
        "message": "以下约束在对偶射线中具有非零乘子，是导致不可行的主要冲突来源：",
        "conflicts": conflicts,
    }


# ================== 核心求解 ==================
def run_lp(ing_data, req_data):
    try:
        df_ing = pd.DataFrame(ing_data)
        df_req = pd.DataFrame(req_data)
    except Exception as e:
        return {"status": "error", "message": f"数据转换失败: {str(e)}"}

    if '营养素' not in df_req.columns:
        return {"status": "error", "message": "营养文件缺少列: 营养素"}

    nutrient_names = [str(n) for n in df_req['营养素'].tolist()]
    errs = validate_inputs(df_ing, df_req, nutrient_names)
    if errs:
        return {"status": "error", "message": "数据校验失败：\n" + "\n".join(errs)}

    ingredients = [str(n) for n in df_ing['原料名称'].tolist()]
    n = len(ingredients)
    m = len(nutrient_names)

    price_base = np.array([parse_numeric(v, 0) for v in df_ing['价格']], dtype=np.double)
    lb_ing = np.array([parse_numeric(v, 0) for v in df_ing['用量下限%']], dtype=np.double) / 100.0
    ub_ing = np.array([parse_numeric(v, 100) for v in df_ing['用量上限%']], dtype=np.double) / 100.0

    lb_nut = np.array([parse_numeric(v, 0) for v in df_req['下限']], dtype=np.double)
    ub_nut = np.array([parse_numeric(v, 1e9) for v in df_req['上限']], dtype=np.double)

    content = np.zeros((n, m), dtype=np.double)
    for j, nut in enumerate(nutrient_names):
        if nut in df_ing.columns:
            col = df_ing[nut].tolist()
            for i in range(n):
                content[i, j] = parse_numeric(col[i], 0)

    # ---------- 主模型 ----------
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.addCols(n, price_base, np.zeros(n), np.full(n, INF), 0, 0, 0, 0)

    row_idx = 0
    h.addRow(1.0, 1.0, n, np.arange(n, dtype=np.int32), np.ones(n, dtype=np.double))
    row_idx += 1

    ing_ub_rows = [None] * n
    for i in range(n):
        if ub_ing[i] > lb_ing[i] + 1e-9:
            h.addRow(-INF, ub_ing[i], 1, np.array([i], dtype=np.int32), np.array([1.0], dtype=np.double))
            ing_ub_rows[i] = row_idx
            row_idx += 1

    ing_lb_rows = [None] * n
    for i in range(n):
        h.addRow(lb_ing[i], INF, 1, np.array([i], dtype=np.int32), np.array([1.0], dtype=np.double))
        ing_lb_rows[i] = row_idx
        row_idx += 1

    nut_lb_rows = [None] * m
    for j in range(m):
        idx_list = [i for i in range(n) if content[i, j] != 0.0]
        val_list = [content[i, j] for i in idx_list]
        h.addRow(lb_nut[j], INF, len(idx_list),
                 np.array(idx_list, dtype=np.int32), np.array(val_list, dtype=np.double))
        nut_lb_rows[j] = row_idx
        row_idx += 1

    nut_ub_rows = [None] * m
    for j in range(m):
        idx_list = [i for i in range(n) if content[i, j] != 0.0]
        val_list = [content[i, j] for i in idx_list]
        h.addRow(-INF, ub_nut[j], len(idx_list),
                 np.array(idx_list, dtype=np.int32), np.array(val_list, dtype=np.double))
        nut_ub_rows[j] = row_idx
        row_idx += 1

    h.run()
    model_status = h.getModelStatus()

    if model_status != highspy.HighsModelStatus.kOptimal:
        diag = diagnose_infeasibility(
            h, ingredients, nutrient_names,
            ing_lb_rows, ing_ub_rows, nut_lb_rows, nut_ub_rows,
        )
        base_msg = "无最优解。请检查营养指标或原料限制是否矛盾。"
        if model_status == highspy.HighsModelStatus.kInfeasible:
            base_msg = "模型不可行（Infeasible）。"
        return {
            "status": "error",
            "message": base_msg + "\n" + diag.get("message", ""),
            "infeasible_info": diag,
        }

    solution = h.getSolution()
    info = h.getInfo()

    x_val = np.array(solution.col_value, dtype=np.double)
    row_dual = np.array(solution.row_dual, dtype=np.double)
    col_dual = np.array(solution.col_dual, dtype=np.double)
    base_obj = float(info.objective_function_value)

    try:
        base_basis = h.getBasis()
    except Exception:
        base_basis = None

    status_r, ranging = h.getRanging()
    if status_r != highspy.HighsStatus.kOk:
        return {"status": "error", "message": "灵敏度分析获取失败"}

    def safe_idx(arr, idx, default=0.0):
        try:
            if idx is not None and idx < len(arr):
                return arr[idx]
        except Exception:
            pass
        return default

    def _is_inf(v):
        if v is None:
            return True
        try:
            return np.isinf(v) or abs(float(v)) >= INF / 2
        except Exception:
            return True

    def _fmt_pct_frac(v):
        if v is None: return "-"
        if _is_inf(v): return "∞"
        try: return round(float(v) * 100, 4)
        except Exception: return "-"

    def _fmt_raw(v):
        if v is None: return "-"
        if _is_inf(v): return "∞"
        try: return round(float(v), 4)
        except Exception: return "-"

    def _price_bound(rv, is_lower=True):
        if _is_inf(rv): return "-∞" if is_lower else "∞"
        try: return round(float(rv), 2)
        except Exception: return "-∞" if is_lower else "∞"

    # ---- 用于容差法计算的累加器 ----
    obj_sum = 0.0
    rhs_sum = 0.0

    result_recipe = []
    for i, ing in enumerate(ingredients):
        qty = float(x_val[i]) * 100.0
        lb_i, ub_i, xi = float(lb_ing[i]), float(ub_ing[i]), float(x_val[i])
        is_fixed = (ub_i - lb_i) < 1e-9
        
        if is_fixed:
            result_recipe.append({
                "原料名称": ing, "结果%": round(qty, 4), "递减成本": "-",
                "当前价格": float(price_base[i]), "价格下限": "-", "价格上限": "-",
                "下限影子价格": "-", "下限允许增加": "-", "下限允许减少": "-",
                "上限影子价格": "-", "上限允许增加": "-", "上限允许减少": "-",
                "基状态": "固定"
            })
            continue

        reduced_cost = 0.0 if abs(xi - ub_i) < 1e-6 else (
            float(col_dual[i]) if i < len(col_dual) and abs(col_dual[i]) > 1e-6 else 0.0
        )
        if reduced_cost != 0.0:
            reduced_cost = round(reduced_cost, 4)

        cost_dn_val = safe_idx(ranging.col_cost_dn.value_, i, price_base[i])
        cost_up_val = safe_idx(ranging.col_cost_up.value_, i, price_base[i])
        price_lower = _price_bound(cost_dn_val, is_lower=True)
        price_upper = _price_bound(cost_up_val, is_lower=False)

        dual_ub, inc_ub_disp, dec_ub_disp = 0.0, "-", "-"
        ub_r = ing_ub_rows[i]
        if ub_r is not None:
            base_dual_ub_raw = float(row_dual[ub_r]) if abs(xi - ub_i) < 1e-6 else 0.0
            dual_ub = base_dual_ub_raw / 100.0
            if abs(base_dual_ub_raw) > 1e-7 or abs(xi - ub_i) < 1e-5:
                inc_ub, dec_ub = row_sensitivity(h, ub_r, 'upper', ub_i, xi, base_obj, base_dual_ub_raw, base_basis)
            else:
                inc_ub, dec_ub = INF, max(0.0, ub_i - xi)
            inc_ub_disp, dec_ub_disp = _fmt_pct_frac(inc_ub), _fmt_pct_frac(dec_ub)

        dual_lb, inc_lb_disp, dec_lb_disp = 0.0, "-", "-"
        lb_r = ing_lb_rows[i]
        if lb_r is not None:
            base_dual_lb_raw = float(row_dual[lb_r]) if abs(xi - lb_i) < 1e-6 else 0.0
            dual_lb = base_dual_lb_raw / 100.0
            if abs(base_dual_lb_raw) > 1e-7 or abs(xi - lb_i) < 1e-5:
                inc_lb, dec_lb = row_sensitivity(h, lb_r, 'lower', lb_i, xi, base_obj, base_dual_lb_raw, base_basis)
            else:
                inc_lb, dec_lb = max(0.0, xi - lb_i), INF
            inc_lb_disp, dec_lb_disp = _fmt_pct_frac(inc_lb), _fmt_pct_frac(dec_lb)

        # 判断基状态
        if xi <= lb_i + 1e-6:
            basis_status = "在下界"
        elif xi >= ub_i - 1e-6:
            basis_status = "在上界"
        else:
            basis_status = "基"

        # 计算容差累加（目标系数）
        if price_base[i] > 1e-9:
            p_dn = cost_dn_val if not _is_inf(cost_dn_val) else float(price_base[i]) - INF
            p_up = cost_up_val if not _is_inf(cost_up_val) else float(price_base[i]) + INF
            max_change = min(float(price_base[i]) - p_dn, p_up - float(price_base[i]))
            if xi < 1e-6 and reduced_cost > 1e-9:
                max_change = min(max_change, reduced_cost)
            if max_change < INF / 2 and max_change > 1e-9:
                obj_sum += abs(float(price_base[i])) / max_change

        result_recipe.append({
            "原料名称": ing, "结果%": round(qty, 4), "递减成本": reduced_cost,
            "当前价格": float(price_base[i]),
            "价格下限": price_lower, "价格上限": price_upper,
            "下限影子价格": round(dual_lb, 4),
            "下限允许增加": inc_lb_disp, "下限允许减少": dec_lb_disp,
            "上限影子价格": round(dual_ub, 4),
            "上限允许增加": inc_ub_disp, "上限允许减少": dec_ub_disp,
            "基状态": basis_status
        })

    result_nutrients = []
    for j, nut in enumerate(nutrient_names):
        actual = float(np.dot(content[:, j], x_val))
        lb_j, ub_j = float(lb_nut[j]), float(ub_nut[j])
        lb_r, ub_r = nut_lb_rows[j], nut_ub_rows[j]
        base_dual_lb = float(row_dual[lb_r]) if abs(actual - lb_j) < 1e-6 else 0.0
        base_dual_ub = float(row_dual[ub_r]) if abs(actual - ub_j) < 1e-6 else 0.0
        lb_inc, lb_dec = row_sensitivity(h, lb_r, 'lower', lb_j, actual, base_obj, base_dual_lb, base_basis)
        ub_inc, ub_dec = row_sensitivity(h, ub_r, 'upper', ub_j, actual, base_obj, base_dual_ub, base_basis)
        
        ub_disp = "∞" if ub_j >= 1e8 else float(ub_j)
        status_str = "达标" if (lb_j - 1e-4) <= actual <= (ub_j + 1e-4) else "不达标"
        
        # 判断基状态
        if abs(actual - lb_j) < 1e-6 and abs(actual - ub_j) < 1e-6:
            basis_status = "双重紧"
        elif abs(actual - lb_j) < 1e-6:
            basis_status = "紧下界"
        elif abs(actual - ub_j) < 1e-6:
            basis_status = "紧上界"
        else:
            basis_status = "松弛"

        # 计算容差累加（RHS）
        if lb_j > 1e-9 and not _is_inf(lb_inc) and lb_inc > 1e-9:
            rhs_sum += lb_j / lb_inc
        if ub_j < 1e8 and not _is_inf(ub_dec) and ub_dec > 1e-9:
            rhs_sum += ub_j / ub_dec

        result_nutrients.append({
            "营养素": nut, "结果": round(actual, 4), "下限": float(lb_j),
            "上限": ub_disp, "状态": status_str,
            "下界影子价格": round(float(row_dual[lb_r]), 4),
            "下界允许增加": _fmt_raw(lb_inc), "下界允许减少": _fmt_raw(lb_dec),
            "上界影子价格": round(float(row_dual[ub_r]), 4),
            "上界允许增加": _fmt_raw(ub_inc), "上界允许减少": _fmt_raw(ub_dec),
            "基状态": basis_status
        })

    # 计算最终容差
    obj_ratio = 1.0 / obj_sum if obj_sum > 1e-9 else None
    rhs_ratio = 1.0 / rhs_sum if rhs_sum > 1e-9 else None
    overall_sum = obj_sum + rhs_sum
    overall_ratio = 1.0 / overall_sum if overall_sum > 1e-9 else None

    return {
        "status": "success",
        "total_cost": round(base_obj, 2),
        "recipe": result_recipe,
        "nutrients": result_nutrients,
        "tolerance": {
            "objective_ratio": obj_ratio,
            "rhs_ratio": rhs_ratio,
            "overall_ratio": overall_ratio
        }
    }


# ================== 路由 ==================
@app.get("/")
def read_index():
    return HTMLResponse(content=HTML_CONTENT)


@app.get("/api/files")
def get_available_files():
    files = glob.glob('*_ingredients.csv')
    recipes = sorted(f.replace('_ingredients.csv', '') for f in files)
    return {"recipes": recipes}


@app.post("/api/load")
def load_recipe_data(req: LoadRequest):
    recipe_name = req.recipe_name or ""
    if not VALID_RECIPE_RE.match(recipe_name):
        return {"status": "error", "message": "非法的配方名称"}

    available = [f.replace('_ingredients.csv', '') for f in glob.glob('*_ingredients.csv')]
    if recipe_name not in available:
        return {"status": "error", "message": f"找不到配方 '{recipe_name}'"}

    ing_file = f"{recipe_name}_ingredients.csv"
    nut_file = f"{recipe_name}_nutrition.csv"
    if not os.path.exists(nut_file):
        return {"status": "error", "message": f"找不到营养文件 '{nut_file}'"}

    try:
        with open(ing_file, 'rb') as f:
            df_ing = read_csv_with_fallback(f.read())
        with open(nut_file, 'rb') as f:
            df_nut = read_csv_with_fallback(f.read())
        return {
            "status": "success",
            "ingredients": df_ing.where(pd.notnull(df_ing), None).to_dict(orient='records'),
            "requirements": df_nut.where(pd.notnull(df_nut), None).to_dict(orient='records'),
        }
    except Exception as e:
        return {"status": "error", "message": f"文件解析失败: {str(e)}"}


@app.post("/api/upload")
async def upload_csv(ing_file: UploadFile = File(...), nut_file: UploadFile = File(...)):
    try:
        content_ing = await ing_file.read()
        content_nut = await nut_file.read()
        if len(content_ing) > MAX_UPLOAD_SIZE or len(content_nut) > MAX_UPLOAD_SIZE:
            return {"status": "error", "message": "文件过大（最大 10MB）"}

        df_ing = read_csv_with_fallback(content_ing)
        df_nut = read_csv_with_fallback(content_nut)
        return {
            "status": "success",
            "ingredients": df_ing.where(pd.notnull(df_ing), None).to_dict(orient='records'),
            "requirements": df_nut.where(pd.notnull(df_nut), None).to_dict(orient='records'),
        }
    except Exception as e:
        return {"status": "error", "message": f"文件解析失败: {str(e)}"}


@app.post("/api/ai-chat-stream")
async def ai_chat_stream(req: AIChatRequest):
    # 取消默认 Key，仅使用用户传入的 Key
    api_key = (req.api_key or DEFAULT_DEEPSEEK_KEY or "").strip()
    if not api_key:
        return StreamingResponse(
            iter(["data: {\"error\": \"未配置 API Key，请先在 AI 弹窗底部输入您的 Key。\"}\n\n"]),
            media_type="text/event-stream"
        )

    return StreamingResponse(
        call_deepseek_stream(req.messages, api_key, req.model, req.temperature, req.max_tokens),
        media_type="text/event-stream"
    )


@app.post("/api/solve")
def solve_formula(req: SolveRequest):
    try:
        return run_lp(req.ingredients, req.requirements)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": f"服务器错误: {str(e)}"}


@app.post("/api/export")
def export_excel(req: SolveRequest):
    try:
        result = run_lp(req.ingredients, req.requirements)
        excel_buffer = io.BytesIO()

        if result["status"] != "success":
            infeasible = result.get("infeasible_info")
            if infeasible and infeasible.get("conflicts"):
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    df_msg = pd.DataFrame({
                        '项目': ['求解状态', '诊断信息'],
                        '内容': [result.get("message", "无最优解"), infeasible.get("message", "")]
                    })
                    df_msg.to_excel(writer, sheet_name="冲突诊断", index=False)
                    _beautify_header(writer, "冲突诊断", df_msg)
                    _autosize_columns(writer, "冲突诊断", [df_msg])
                    df_conf = pd.DataFrame(infeasible["conflicts"])
                    df_conf.to_excel(writer, sheet_name="冲突诊断", index=False, startrow=len(df_msg) + 3)
                    _beautify_header(writer, "冲突诊断", df_conf, start_row=len(df_msg) + 3)
                    _autosize_columns(writer, "冲突诊断", [df_msg, df_conf])
                excel_buffer.seek(0)
                return Response(
                    content=excel_buffer.getvalue(),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": "attachment; filename=infeasibility_diagnosis.xlsx"}
                )
            return Response(content=result.get("message", "导出失败"), media_type="text/plain", status_code=400)

        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
            df_summary = pd.DataFrame({
                '项目': ['最优总成本'],
                '数值': [result['total_cost']],
                '单位': ['元/吨']
            })
            df_recipe = pd.DataFrame(result['recipe']).fillna('-').astype(object)
            df_recipe_export = df_recipe[['原料名称', '结果%', '当前价格', '价格下限', '价格上限']].copy()
            df_summary.to_excel(writer, sheet_name="配方与成本", index=False, startrow=0)
            df_recipe_export.to_excel(writer, sheet_name="配方与成本", index=False, startrow=3)
            _beautify_header(writer, "配方与成本", df_summary, start_row=0)
            _beautify_header(writer, "配方与成本", df_recipe_export, start_row=3)
            _autosize_columns(writer, "配方与成本", [df_summary, df_recipe_export])

            df_nut = pd.DataFrame(result['nutrients']).fillna('-').astype(object)
            df_nut_export = df_nut[['营养素', '结果', '下限', '上限', '状态', '下界影子价格', '上界影子价格']].copy()
            df_nut_export.to_excel(writer, sheet_name="营养分析", index=False)
            _beautify_header(writer, "营养分析", df_nut_export)
            _autosize_columns(writer, "营养分析", [df_nut_export])

            df_sens_nut = df_nut[['营养素', '下界允许增加', '下界允许减少', '上界允许增加', '上界允许减少']].copy()
            df_sens_nut.to_excel(writer, sheet_name="营养灵敏度", index=False)
            _beautify_header(writer, "营养灵敏度", df_sens_nut)
            _autosize_columns(writer, "营养灵敏度", [df_sens_nut])

            df_sens_ing = df_recipe[['原料名称', '递减成本', '下限影子价格', '下限允许增加',
                                     '下限允许减少', '上限影子价格', '上限允许增加', '上限允许减少']].copy()
            df_sens_ing.to_excel(writer, sheet_name="原料灵敏度", index=False)
            _beautify_header(writer, "原料灵敏度", df_sens_ing)
            _autosize_columns(writer, "原料灵敏度", [df_sens_ing])

        excel_buffer.seek(0)
        return Response(
            content=excel_buffer.getvalue(),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=feed_formula_report.xlsx"}
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return Response(content=f"导出错误: {str(e)}", media_type="text/plain", status_code=500)


# ================== 内嵌前端 HTML ==================
HTML_CONTENT = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FKX 云端高级营养配方系统</title>
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <style>
        :root { --primary: #3b82f6; --emerald: #10b981; --orange: #f97316; --purple: #8b5cf6; --bg: #f3f4f6; --text: #1f2937; --border: #e5e7eb; }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background-color: var(--bg); color: var(--text); padding: 10px; font-size: 14px; }
        .flex { display: flex; } .flex-wrap { flex-wrap: wrap; } .justify-between { justify-content: space-between; }
        .justify-center { justify-content: center; } .items-center { align-items: center; }
        .gap-2 { gap: 8px; } .mt-2 { margin-top: 8px; } .mt-4 { margin-top: 16px; } .mb-4 { margin-bottom: 16px; }
        .hidden { display: none !important; }
        .card { background: white; border-radius: 8px; padding: 15px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 16px; border: 1px solid #f3f4f6; }
        .header { background: white; padding: 15px; border-radius: 8px; display: flex; align-items: center; gap: 12px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        .header-icon { width: 40px; height: 40px; background: linear-gradient(135deg, var(--primary), var(--emerald)); border-radius: 8px; display: flex; align-items: center; justify-content: center; color: white; }
        .header-title { font-size: 20px; font-weight: bold; color: #1e3a8a; background: linear-gradient(to right, #1e40af, #059669); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px; }
        select, input[type="number"], input[type="file"] { padding: 8px; border: 1px solid var(--border); border-radius: 4px; font-size: 14px; outline: none; }
        select { background-color: #eff6ff; color: #1d4ed8; font-weight: bold; }
        .btn-green { background-color: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; padding: 8px 12px; border-radius: 4px; cursor: pointer; font-weight: bold; }
        .btn-blue { background-color: var(--primary); color: white; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold; }
        .btn-purple { background: linear-gradient(135deg, #a855f7, #6366f1); color: white; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold; display: flex; align-items: center; gap: 6px; box-shadow: 0 2px 4px rgba(139, 92, 246, 0.3); transition: all 0.2s;}
        .btn-purple:hover { transform: translateY(-1px); box-shadow: 0 4px 6px rgba(139, 92, 246, 0.4); }
        .btn-orange { background-color: var(--orange); color: white; border: none; padding: 15px; border-radius: 8px; cursor: pointer; font-size: 18px; font-weight: bold; width: 100%; margin-top: 20px; }
        .btn-orange:disabled, .btn-blue:disabled, .btn-purple:disabled { opacity: 0.7; cursor: not-allowed; transform: none; }
        .btn-mini { background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: bold; }
        .btn-mini:hover { background: #e2e8f0; }
        .cost-display { margin-left: auto; text-align: right; }
        .cost-display .label { font-size: 12px; color: #6b7280; }
        .cost-display .value { font-size: 24px; font-weight: bold; color: var(--orange); font-family: monospace; }
        .table-wrapper { overflow-x: auto; width: 100%; border: 1px solid var(--border); border-radius: 4px; margin-top: 10px; }
        table { width: 100%; border-collapse: collapse; text-align: center; white-space: nowrap; min-width: 500px; }
        th, td { padding: 10px 8px; border: 1px solid var(--border); font-size: 13px; }
        th { background-color: #f8fafc; font-weight: 600; color: #475569; }
        input[type="number"] { width: 100%; border: none; background: transparent; text-align: center; font-family: monospace; padding: 4px; }
        input[type="number"]:focus { background-color: #eff6ff; outline: 1px solid var(--primary); border-radius: 2px; }
        .grid-2 { display: grid; grid-template-columns: 1fr; gap: 16px; }
        @media (min-width: 900px) { .grid-2 { grid-template-columns: 1fr 1fr; } .btn-orange { width: auto; padding: 15px 50px; } body { padding: 20px; } }
        .section-title { font-size: 14px; font-weight: bold; color: #374151; border-left: 4px solid var(--primary); padding-left: 8px; margin-bottom: 8px; }
        .section-title.green { border-left-color: var(--emerald); }
        .section-title.purple { border-left-color: #8b5cf6; }
        .section-title.red { border-left-color: #dc2626; color: #991b1b; }
        .text-green { color: #059669; font-weight: bold; font-family: monospace; }
        .text-red { color: #dc2626; font-weight: bold; font-family: monospace; }
        .text-gray { color: #9ca3af; font-family: monospace; }
        .text-blue { color: var(--primary); font-weight: bold; font-family: monospace; }
        .text-purple { color: #7c3aed; font-weight: bold; font-family: monospace; }
        .status-pass { color: #059669; font-weight: bold; } .status-fail { color: #dc2626; font-weight: bold; }
        .basis-basic { color: #059669; font-weight: bold; font-size: 12px; } .basis-bound { color: #dc2626; font-weight: bold; font-size: 12px; } .basis-slack { color: #9ca3af; font-size: 12px; }
        .msg-box { background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; padding: 10px 12px; border-radius: 6px; font-size: 13px; line-height: 1.5; white-space: pre-wrap; }
        .msg-box.info { background: #eff6ff; border-color: #bfdbfe; color: #1e40af; }
        .msg-box.purple { background: #f5f3ff; border-color: #ddd6fe; color: #5b21b6; }

        .modal-overlay { position: fixed; top: 0; left: 0; right: 0; bottom: 0; background: rgba(15, 23, 42, 0.6); backdrop-filter: blur(2px); display: flex; justify-content: center; align-items: center; z-index: 1000; padding: 15px; }
        .modal-content { background: white; border-radius: 12px; width: 100%; max-width: 880px; max-height: 100%; display: flex; flex-direction: column; box-shadow: 0 10px 25px rgba(0,0,0,0.2); overflow: hidden; }
        .modal-header { flex-shrink: 0; display: flex; justify-content: space-between; align-items: center; padding: 15px 20px; border-bottom: 1px solid var(--border); background: #f8fafc; }
        .modal-footer { flex-shrink: 0; display: flex; padding: 15px; border-top: 1px solid var(--border); background: #f8fafc; gap: 10px; }
        .modal-body { padding: 20px; overflow-y: auto; flex: 1; min-height: 0; font-size: 14px; line-height: 1.7; color: #334155; }
        .modal-header h3 { margin: 0; font-size: 16px; color: #1e293b; display: flex; align-items: center; gap: 8px;}
        .close-btn { background: none; border: none; font-size: 26px; cursor: pointer; color: #64748b; line-height: 1; }
        .close-btn:hover { color: #0f172a; }
        .modal-footer input[type="text"] { flex: 1; padding: 10px 15px; border: 1px solid #cbd5e1; border-radius: 20px; outline: none; font-size: 14px; transition: border-color 0.2s; }
        .modal-footer input[type="text"]:focus { border-color: var(--purple); }
        .modal-footer button { background: var(--purple); color: white; border: none; padding: 0 20px; border-radius: 20px; cursor: pointer; font-weight: bold; transition: background 0.2s; }
        .modal-footer button:hover { background: #7c3aed; }
        .modal-footer button:disabled { background: #cbd5e1; cursor: not-allowed; }
        .quick-questions { flex-shrink: 0; display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 15px; border-top: 1px solid var(--border); background: #fafafa; }
        .quick-questions button { background: white; border: 1px solid #ddd6fe; color: #6d28d9; padding: 5px 10px; border-radius: 14px; cursor: pointer; font-size: 12px; transition: all 0.15s; }
        .quick-questions button:hover { background: #f5f3ff; border-color: #a78bfa; }
        .quick-questions button:disabled { opacity: 0.5; cursor: not-allowed; }

        .modal-body h1, .modal-body h2, .modal-body h3 { margin-top: 1.2em; margin-bottom: 0.6em; color: #1e293b; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px;}
        .modal-body h1 { font-size: 20px; } .modal-body h2 { font-size: 18px; } .modal-body h3 { font-size: 16px; }
        .modal-body p { margin-bottom: 1em; }
        .modal-body ul, .modal-body ol { margin-left: 20px; margin-bottom: 1em; }
        .modal-body table { width: 100%; border-collapse: collapse; margin-bottom: 1em; font-size: 13px; min-width: auto; }
        .modal-body th, .modal-body td { border: 1px solid #e2e8f0; padding: 8px 12px; text-align: left; }
        .modal-body th { background-color: #f1f5f9; font-weight: 600; }
        .modal-body code { background: #f1f5f9; padding: 2px 4px; border-radius: 4px; font-family: monospace; color: #db2777; }
        .modal-body blockquote { border-left: 4px solid #cbd5e1; padding-left: 10px; color: #64748b; margin-bottom: 1em; background: #f8fafc; padding: 10px; border-radius: 4px; }
        .chat-user { background: #f3f4f6; border-radius: 8px 8px 0 8px; padding: 10px 15px; margin: 15px 0 15px auto; width: fit-content; max-width: 80%; text-align: left; color: #1e293b; }
        .chat-ai { background: white; border-radius: 8px 8px 8px 0; padding: 15px; margin: 15px auto 15px 0; width: fit-content; max-width: 95%; text-align: left; box-shadow: 0 1px 2px rgba(0,0,0,0.05); border: 1px solid #f1f5f9; }
        .cursor-blink { display: inline-block; width: 6px; height: 15px; background-color: var(--purple); animation: blink 1s step-end infinite; vertical-align: text-bottom; margin-left: 2px; }
        @keyframes blink { 50% { opacity: 0; } }

        /* 悬浮球样式 */
        .ai-float-ball {
            position: fixed;
            bottom: 30px;
            right: 30px;
            width: 56px;
            height: 56px;
            background: linear-gradient(135deg, #a855f7, #6366f1);
            border-radius: 50%;
            display: flex;
            justify-content: center;
            align-items: center;
            color: white;
            cursor: pointer;
            box-shadow: 0 4px 12px rgba(139, 92, 246, 0.4);
            z-index: 999;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .ai-float-ball:hover {
            transform: scale(1.1);
            box-shadow: 0 6px 16px rgba(139, 92, 246, 0.6);
        }
        .ai-float-ball svg {
            animation: float-pulse 2s infinite;
        }
        @keyframes float-pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.15); }
            100% { transform: scale(1); }
        }
    </style>
</head>
<body>

    <header class="header">
        <div class="header-icon">
            <svg width="24" height="24" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z"></path></svg>
        </div>
        <h1 class="header-title">FKX云端高级营养配方系统</h1>
    </header>

    <div class="card">
        <div class="controls">
            <select id="recipeSelector" onchange="loadRecipe()">
                <option value="">-- 加载本地预设 --</option>
            </select>
            <span style="color:#d1d5db;">|</span>
            <input type="file" id="ingFile" accept=".csv" class="hidden" onchange="handleFileSelect()">
            <input type="file" id="nutFile" accept=".csv" class="hidden" onchange="handleFileSelect()">
            <button class="btn-green" onclick="document.getElementById('ingFile').click()">1. 选原料CSV</button>
            <button class="btn-green" onclick="document.getElementById('nutFile').click()">2. 选营养CSV</button>
            <span id="uploadStatus" style="font-size:12px; color:#dc2626; font-weight:bold; margin-left:10px;"></span>
        </div>

        <div class="flex justify-between items-center mt-2" style="flex-wrap: wrap; gap: 10px;">
            <div class="cost-display">
                <div class="label">总成本 (元/吨)</div>
                <div class="value" id="displayCost">0.00</div>
            </div>

            <div class="flex gap-2 items-center">
                <button class="btn-purple" onclick="toggleAIModal()" id="aiBtn">
                    <svg width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path></svg>
                    <span id="aiBtnText">AI 深度解读</span>
                </button>
                <button class="btn-blue" onclick="exportExcel()" id="exportBtn">导出 Excel</button>
            </div>
        </div>
    </div>

    <div class="grid-2">
        <div class="card">
            <h2 class="section-title">原料数据库 &amp; 配方结果</h2>
            <div class="table-wrapper">
                <table id="ingredientTable">
                    <thead><tr><th>原料名称</th><th>价格(¥/t)</th><th>下限%</th><th>上限%</th><th>结果%</th><th>基状态</th></tr></thead>
                    <tbody><tr><td colspan="6" style="color:#9ca3af; padding:20px;">请选择或上传配方数据</td></tr></tbody>
                </table>
            </div>
        </div>

        <div class="card">
            <h2 class="section-title green">营养指标限制 &amp; 结果</h2>
            <div class="table-wrapper">
                <table id="nutrientTable">
                    <thead><tr><th>营养素</th><th>最小值</th><th>最大值</th><th>计算结果</th><th>状态</th><th>基状态</th></tr></thead>
                    <tbody><tr><td colspan="6" style="color:#9ca3af; padding:20px;">请选择或上传配方数据</td></tr></tbody>
                </table>
            </div>
        </div>
    </div>

    <div id="infeasiblePanel" class="card hidden mt-4" style="border-color:#fecaca;">
        <h2 class="section-title red">⚠️ 模型不可行 · 冲突约束诊断</h2>
        <div id="infeasibleMessage" class="msg-box mt-2"></div>
        <div id="infeasibleConflictWrapper" class="table-wrapper hidden">
            <table id="infeasibleConflictTable">
                <thead><tr><th>类型</th><th>名称</th><th>约束侧</th><th>射线乘子</th><th>诊断</th></tr></thead>
                <tbody></tbody>
            </table>
        </div>
        <p style="font-size:12px; color:#6b7280; margin-top:10px; line-height:1.5;">
            提示：对偶射线中非零乘子所对应的约束，构成了一组互相矛盾的组合。调整其中之一（如放宽上限、降低下限）通常即可恢复可行解。
        </p>
    </div>

    <div id="sensitivityPanel" class="card hidden mt-4">
        <h2 class="section-title purple">📈 灵敏度分析 (Sensitivity Analysis)</h2>
        <div id="toleranceBar" class="msg-box purple hidden mt-2">
            <b>📐 容差法稳健性：</b> 所有目标系数（原料价格）同时变化不超过 <b id="toleranceObj">-</b>、
            所有 RHS（营养上下限）同时变化不超过 <b id="toleranceRhs">-</b> 时，
            当前最优基保持不变。综合稳健性边界：<b id="toleranceOverall" style="font-size:15px;">-</b>。
        </div>

        <h3 style="font-size:12px; margin: 15px 0 8px 0; color:#4b5563;">1. 原料价格与配方边界灵敏度</h3>
        <div class="table-wrapper">
            <table id="priceRangeTable">
                <thead>
                    <tr>
                        <th rowspan="2" style="border-right:2px solid #e2e8f0;">原料名称</th>
                        <th rowspan="2">递减成本<br><span style="font-size:10px;font-weight:normal;">(元/吨/1%)</span></th>
                        <th rowspan="2">当前价格</th>
                        <th rowspan="2" style="border-right:2px solid #e2e8f0;">价格变动范围(¥)</th>
                        <th colspan="3" style="background:#eff6ff; border-right:1px solid #e2e8f0;">下限约束(%)</th>
                        <th colspan="3" style="background:#fef2f2;">上限约束(%)</th>
                    </tr>
                    <tr>
                        <th>影子价格<br><span style="font-size:10px;font-weight:normal;">(元/吨/1%)</span></th>
                        <th>允许增加</th>
                        <th>允许减少</th>
                        <th>影子价格<br><span style="font-size:10px;font-weight:normal;">(元/吨/1%)</span></th>
                        <th>允许增加</th>
                        <th>允许减少</th>
                    </tr>
                </thead>
                <tbody></tbody>
            </table>
        </div>

        <h3 style="font-size:12px; margin: 20px 0 8px 0; color:#4b5563;">2. 营养指标影子价格与允许范围</h3>
        <div class="table-wrapper">
            <table id="rhsRangeTable">
                <thead>
                    <tr>
                        <th rowspan="2" style="border-right:2px solid #e2e8f0;">营养素</th>
                        <th colspan="3" style="background:#eff6ff; border-right:1px solid #e2e8f0;">下界 (Min)</th>
                        <th colspan="3" style="background:#fef2f2;">上界 (Max)</th>
                    </tr>
                    <tr>
                        <th>影子价格<br><span style="font-size:10px;font-weight:normal;">(元/吨/1单位)</span></th>
                        <th>允许增加</th>
                        <th>允许减少</th>
                        <th>影子价格<br><span style="font-size:10px;font-weight:normal;">(元/吨/1单位)</span></th>
                        <th>允许增加</th>
                        <th>允许减少</th>
                    </tr>
                </thead>
                <tbody></tbody>
            </table>
        </div>
    </div>

    <div class="flex justify-center mb-4">
        <button onclick="calculate()" id="calcBtn" class="btn-orange">运 行 计 算</button>
    </div>

    <div id="aiModal" class="modal-overlay hidden">
        <div class="modal-content">
            <div class="modal-header">
                <h3>
                    <svg width="20" height="20" fill="none" stroke="#8b5cf6" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path></svg>
                    DeepSeek 专家智能解读
                </h3>
                <div style="display:flex; gap:8px; align-items:center;">
                    <button class="btn-mini" onclick="reAnalyze()" id="reAnalyzeBtn">重新解读</button>
                    <!-- 新增最小化按钮 -->
                    <button class="btn-mini" onclick="minimizeAIModal()" id="minimizeBtn" title="最小化">—</button>
                    <button class="close-btn" onclick="closeAIModal()">&times;</button>
                </div>
            </div>
            <div class="modal-body" id="aiContent"></div>
            <div class="quick-questions" id="quickQuestions">
                <button onclick="askQuick('请解释影子价格的经济学含义')" id="qq1">影子价格怎么理解？</button>
                <button onclick="askQuick('若想进一步降低成本，优先调整哪些原料或约束？')" id="qq2">如何进一步降本？</button>
                <button onclick="askQuick('若模型不可行，请给出具体的修复顺序')" id="qq3">不可行怎么修？</button>
                <button onclick="askQuick('为什么有些原料用量为 0？')" id="qq4">为何用量为 0？</button>
            </div>
            <!-- 修改区域开始：增加 API Key 输入框 -->
            <div class="modal-footer" style="flex-direction: column; gap: 10px; padding: 10px 15px;">
                <div style="display: flex; gap: 8px; width: 100%;">
                    <input type="password" id="apiKeyInput" placeholder="必填：请输入您的 DeepSeek API Key (sk-...)" style="flex: 1; padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 20px; outline: none; font-size: 12px;">
                    <button class="btn-mini" onclick="saveApiKey()" style="border-radius: 20px; background: #cbd5e1; color: #334155;">保存 Key</button>
                </div>
                <div style="display: flex; gap: 10px; width: 100%;">
                    <input type="text" id="aiInput" placeholder="对配方分析有疑问？可以在这里继续追问..." onkeypress="handleEnter(event)">
                    <button id="aiSendBtn" onclick="sendAIChat()">发送</button>
                </div>
            </div>
            <!-- 修改区域结束 -->
        </div>
    </div>

    <!-- 最小化后的悬浮球 -->
    <div id="aiFloatBall" class="ai-float-ball hidden" onclick="restoreAIModal()" title="展开 AI 解读">
        <svg width="24" height="24" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path>
        </svg>
    </div>

    <script>
        let ingredients = [];
        let requirements = [];
        let uploadedIngFile = null;
        let uploadedNutFile = null;
        let lastSolveResult = null;
        let coreContextPrompt = "";

        const EXTREME_THRESHOLD = 100000;
        const AI_CHAT_SYSTEM_PROMPT = "你是饲料配方专家。请用最简练的语言直接回答，字数<80字。禁止用表格，只用无序列表。";

        function escapeHtml(s) {
            if (s === null || s === undefined) return '';
            return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
        }

        function toNumber(v, fallback = 0) {
            const n = Number(v);
            return Number.isFinite(n) ? n : fallback;
        }

        function fmtValue(v, digits = 3) {
            if (v === null || v === undefined) return '-';
            if (typeof v === 'string') return v;
            if (!Number.isFinite(Number(v))) return String(v);
            return Number(v).toFixed(digits);
        }

        function formatPrice(v) {
            if (v === null || v === undefined || v === '-') return '-';
            if (typeof v === 'string') return v;
            const n = Number(v);
            if (!Number.isFinite(n)) return String(v);
            if (n >= EXTREME_THRESHOLD) return '≈∞';
            if (n <= -EXTREME_THRESHOLD) return '-≈∞';
            return n;
        }

        function basisClass(label) {
            if (!label || label === '-') return 'text-gray';
            if (label === '基') return 'basis-basic';
            if (label === '在下界' || label === '紧下界') return 'basis-bound';
            if (label === '在上界' || label === '紧上界') return 'basis-bound';
            if (label === '双重紧') return 'basis-bound';
            if (label === '松弛' || label === '非基' || label === '零') return 'basis-slack';
            if (label === '固定') return 'text-blue';
            return 'text-gray';
        }

        window.onload = async () => {
            // 读取保存的 API Key
            const savedKey = localStorage.getItem('deepseek_api_key');
            if (savedKey) {
                document.getElementById('apiKeyInput').value = savedKey;
            }

            try {
                const res = await fetch('/api/files');
                const data = await res.json();
                const select = document.getElementById('recipeSelector');
                (data.recipes || []).forEach(r => {
                    const opt = document.createElement('option');
                    opt.value = r;
                    opt.innerText = r;
                    select.appendChild(opt);
                });
            } catch (e) { console.error("加载列表失败", e); }
        };

        // 新增：保存 API Key 到本地
        function saveApiKey() {
            const key = document.getElementById('apiKeyInput').value.trim();
            if (key) {
                localStorage.setItem('deepseek_api_key', key);
                alert('API Key 已保存到当前浏览器！');
            } else {
                localStorage.removeItem('deepseek_api_key');
                alert('已清除自定义 Key。请注意：如果不输入 Key，AI 功能将无法使用。');
            }
        }

        function handleFileSelect() {
            const ingInput = document.getElementById('ingFile');
            const nutInput = document.getElementById('nutFile');
            if (ingInput.files.length > 0) uploadedIngFile = ingInput.files[0];
            if (nutInput.files.length > 0) uploadedNutFile = nutInput.files[0];

            if (uploadedIngFile) document.getElementById('uploadStatus').innerText = "原料已选✅ ";
            if (uploadedNutFile) document.getElementById('uploadStatus').innerText += "营养已选✅";
            if (uploadedIngFile && uploadedNutFile) uploadData();
        }

        function uploadData() {
            const formData = new FormData();
            formData.append("ing_file", uploadedIngFile);
            formData.append("nut_file", uploadedNutFile);
            document.getElementById('uploadStatus').innerText = "正在解析...";

            const xhr = new XMLHttpRequest();
            xhr.open("POST", window.location.origin + "/api/upload", true);
            xhr.onload = function () {
                if (xhr.status === 200) {
                    try {
                        const data = JSON.parse(xhr.responseText);
                        if (data.status === 'success') {
                            processLoadedData(data);
                            document.getElementById('uploadStatus').innerText = "✅ 上传成功";
                            document.getElementById('ingFile').value = '';
                            document.getElementById('nutFile').value = '';
                            uploadedIngFile = null;
                            uploadedNutFile = null;
                        } else {
                            alert("解析失败: " + (data.message || '未知错误'));
                            document.getElementById('uploadStatus').innerText = "❌ 上传失败";
                        }
                    } catch (e) { alert("数据解析异常，请检查文件格式！"); }
                } else { alert("服务器返回错误: " + xhr.status); }
            };
            xhr.onerror = function () { alert("网络请求失败！"); };
            xhr.send(formData);
        }

        async function loadRecipe() {
            const name = document.getElementById('recipeSelector').value;
            if (!name) return;
            try {
                const res = await fetch('/api/load', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ recipe_name: name })
                });
                const data = await res.json();
                if (data.status === 'success') {
                    processLoadedData(data);
                    document.getElementById('uploadStatus').innerText = "✅ 预设加载成功";
                } else { alert("加载失败: " + (data.message || '未知错误')); }
            } catch (e) { alert("请求失败: " + e.message); }
        }

        function processLoadedData(data) {
            ingredients = (data.ingredients || []).map(i => ({
                name: i['原料名称'],
                price: toNumber(i['价格'], 0),
                min_limit: toNumber(i['用量下限%'], 0),
                max_limit: toNumber(i['用量上限%'], 100),
                ...i
            }));
            requirements = (data.requirements || []).map(r => ({
                label: r['营养素'],
                min: toNumber(r['下限'], 0),
                max: toNumber(r['上限'], 1e9),
                ...r
            }));
            renderTables();
            document.getElementById('sensitivityPanel').classList.add('hidden');
            hideInfeasiblePanel();
            document.getElementById('displayCost').innerText = "0.00";
            lastSolveResult = null;
            coreContextPrompt = "";
        }

        function renderTables() {
            document.querySelector("#ingredientTable tbody").innerHTML = ingredients.map((ing, i) => `
                <tr>
                    <td style="text-align:left; font-weight:500;">${escapeHtml(ing.name)}</td>
                    <td><input type="number" step="1" value="${escapeHtml(ing.price)}" onchange="if(!isNaN(this.value)) ingredients[${i}].price = parseFloat(this.value)"></td>
                    <td><input type="number" step="0.1" value="${escapeHtml(ing.min_limit)}" onchange="if(!isNaN(this.value)) ingredients[${i}].min_limit = parseFloat(this.value)"></td>
                    <td><input type="number" step="0.1" value="${escapeHtml(ing.max_limit)}" onchange="if(!isNaN(this.value)) ingredients[${i}].max_limit = parseFloat(this.value)"></td>
                    <td id="res-ing-${i}" class="text-gray">-</td>
                    <td id="basis-ing-${i}" class="text-gray">-</td>
                </tr>
            `).join('');

            document.querySelector("#nutrientTable tbody").innerHTML = requirements.map((req, i) => `
                <tr>
                    <td style="text-align:left; font-weight:500;">${escapeHtml(req.label)}</td>
                    <td><input type="number" step="0.01" value="${escapeHtml(req.min)}" onchange="if(!isNaN(this.value)) requirements[${i}].min = parseFloat(this.value)"></td>
                    <td><input type="number" step="0.01" value="${escapeHtml(req.max)}" onchange="if(!isNaN(this.value)) requirements[${i}].max = parseFloat(this.value)"></td>
                    <td id="res-req-${i}" class="text-gray">-</td>
                    <td id="res-status-${i}">-</td>
                    <td id="basis-req-${i}" class="text-gray">-</td>
                </tr>
            `).join('');
        }

        function buildPayload() {
            return {
                ingredients: ingredients.map(i => ({
                    "原料名称": i.name, "价格": i.price, "用量下限%": i.min_limit, "用量上限%": i.max_limit,
                    ...Object.fromEntries(requirements.map(r => [r.label, i[r.label]]))
                })),
                requirements: requirements.map(r => ({ "营养素": r.label, "下限": r.min, "上限": r.max }))
            };
        }

        function hideInfeasiblePanel() { document.getElementById('infeasiblePanel').classList.add('hidden'); }

        function renderInfeasiblePanel(data) {
            const panel = document.getElementById('infeasiblePanel');
            const msgEl = document.getElementById('infeasibleMessage');
            const wrapper = document.getElementById('infeasibleConflictWrapper');
            const tbody = document.querySelector('#infeasibleConflictTable tbody');

            msgEl.textContent = data.message || '模型不可行。';
            const info = data.infeasible_info || {};
            const conflicts = info.conflicts || [];

            if (!conflicts.length) {
                wrapper.classList.add('hidden');
                tbody.innerHTML = '';
            } else {
                wrapper.classList.remove('hidden');
                tbody.innerHTML = conflicts.map(c => `
                    <tr>
                        <td>${escapeHtml(c['类型'])}</td>
                        <td style="text-align:left; font-weight:500;">${escapeHtml(c['名称'])}</td>
                        <td>${escapeHtml(c['约束侧'])}</td>
                        <td class="${toNumber(c['射线乘子'], 0) > 0 ? 'text-red' : 'text-green'}">${escapeHtml(c['射线乘子'])}</td>
                        <td style="text-align:left;">${escapeHtml(c['诊断'])}</td>
                    </tr>
                `).join('');
            }
            panel.classList.remove('hidden');
            panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }

        async function calculate() {
            if (ingredients.length === 0) return alert("请先加载或上传配方数据！");
            const btn = document.getElementById('calcBtn');
            btn.innerText = "计算中...";
            btn.disabled = true;

            try {
                const res = await fetch('/api/solve', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(buildPayload())
                });
                const data = await res.json();
                lastSolveResult = data;

                if (data.status === "success") {
                    hideInfeasiblePanel();
                    document.getElementById('displayCost').innerText = toNumber(data.total_cost, 0).toFixed(2);

                    (data.recipe || []).forEach(item => {
                        const idx = ingredients.findIndex(i => i.name === item['原料名称']);
                        if (idx !== -1) {
                            const el = document.getElementById(`res-ing-${idx}`);
                            el.innerText = fmtValue(item['结果%'], 4) + "%";
                            el.className = toNumber(item['结果%']) > 0 ? "text-green" : "text-gray";
                            const basisEl = document.getElementById(`basis-ing-${idx}`);
                            const label = item['基状态'] || '-';
                            basisEl.innerText = label;
                            basisEl.className = basisClass(label);
                        }
                    });

                    (data.nutrients || []).forEach(item => {
                        const idx = requirements.findIndex(r => r.label === item['营养素']);
                        if (idx !== -1) {
                            const resEl = document.getElementById(`res-req-${idx}`);
                            resEl.innerText = fmtValue(item['结果'], 3);
                            resEl.className = "text-blue";
                            const stEl = document.getElementById(`res-status-${idx}`);
                            stEl.innerText = item['状态'];
                            stEl.className = item['状态'] === "达标" ? "status-pass" : "status-fail";
                            const basisEl = document.getElementById(`basis-req-${idx}`);
                            const label = item['基状态'] || '-';
                            basisEl.innerText = label;
                            basisEl.className = basisClass(label);
                        }
                    });
                    renderSensitivityTables(data.recipe || [], data.nutrients || [], data.tolerance || {});
                    generateCoreContext(data);
                } else {
                    renderInfeasiblePanel(data);
                    document.getElementById('sensitivityPanel').classList.add('hidden');
                }
            } catch (err) {
                alert("网络连接失败或计算超时");
            } finally {
                btn.innerText = "运 行 计 算";
                btn.disabled = false;
            }
        }

        function generateCoreContext(result) {
            if (!result || result.status !== "success") {
                coreContextPrompt = `状态: 不可行。冲突：${JSON.stringify(result.infeasible_info?.conflicts || [])}。`;
                return;
            }
            let topNutrients = (result.nutrients || [])
                .filter(n => Math.abs(Number(n['下界影子价格'])) > 0.1 || Math.abs(Number(n['上界影子价格'])) > 0.1)
                .sort((a, b) => {
                    let maxA = Math.max(Math.abs(Number(a['下界影子价格'])), Math.abs(Number(a['上界影子价格'])));
                    let maxB = Math.max(Math.abs(Number(b['下界影子价格'])), Math.abs(Number(b['上界影子价格'])));
                    return maxB - maxA;
                }).slice(0, 2)
                .map(n => {
                    let dual = Math.abs(Number(n['下界影子价格'])) > Math.abs(Number(n['上界影子价格'])) ? n['下界影子价格'] : n['上界影子价格'];
                    return `${n['营养素']}(影价${dual})`;
                });

            let recipeText = (result.recipe || []).filter(r => Number(r['结果%']) > 0).map(r => `${r['原料名称']}${r['结果%']}%`).join(",");

            coreContextPrompt = `[背景] 总成本${result.total_cost}元。核心受限指标: ${topNutrients.join('、')}。配方: ${recipeText}。`;
        }

        function getShadowPriceClass(val) {
            if (val === null || val === '-' || val === undefined) return 'text-gray';
            const n = Number(val);
            if (!Number.isFinite(n)) return 'text-gray';
            if (n > 0) return 'text-red';
            if (n < 0) return 'text-green';
            return 'text-gray';
        }

        function getReducedCostClass(val) {
            if (val === null || val === '-' || val === undefined) return 'text-gray';
            const n = Number(val);
            if (!Number.isFinite(n)) return 'text-gray';
            if (n > 0) return 'text-red';
            if (n < 0) return 'text-green';
            return 'text-gray';
        }

        function renderToleranceBar(tol) {
            const bar = document.getElementById('toleranceBar');
            const objEl = document.getElementById('toleranceObj');
            const rhsEl = document.getElementById('toleranceRhs');
            const overallEl = document.getElementById('toleranceOverall');
            const fmt = (v) => (v === null || v === undefined) ? '不限' : (Number(v) * 100).toFixed(2) + '%';
            objEl.innerText = fmt(tol.objective_ratio);
            rhsEl.innerText = fmt(tol.rhs_ratio);
            overallEl.innerText = fmt(tol.overall_ratio);
            bar.classList.remove('hidden');
        }

        function renderSensitivityTables(recipeData, nutrientData, tolerance) {
            document.querySelector("#priceRangeTable tbody").innerHTML = recipeData.map(r => {
                const rcStr = fmtValue(r['递减成本'], 4);
                const rcCls = getReducedCostClass(r['递减成本']);
                const pMin = formatPrice(r['价格下限']);
                const pMax = formatPrice(r['价格上限']);
                const pDisplay = `${pMin} ~ ${pMax}`;
                return `
                <tr>
                    <td style="text-align:left; font-weight:500; border-right:2px solid #e2e8f0;">${escapeHtml(r['原料名称'])}</td>
                    <td class="${rcCls}">${escapeHtml(rcStr)}</td>
                    <td class="text-gray">${escapeHtml(r['当前价格'])}</td>
                    <td class="text-blue" style="border-right:2px solid #e2e8f0;">${escapeHtml(pDisplay)}</td>
                    <td class="${getShadowPriceClass(r['下限影子价格'])}">${escapeHtml(r['下限影子价格'])}</td>
                    <td class="text-gray">${escapeHtml(r['下限允许增加'])}</td>
                    <td class="text-gray" style="border-right:1px solid #e2e8f0;">${escapeHtml(r['下限允许减少'])}</td>
                    <td class="${getShadowPriceClass(r['上限影子价格'])}">${escapeHtml(r['上限影子价格'])}</td>
                    <td class="text-gray">${escapeHtml(r['上限允许增加'])}</td>
                    <td class="text-gray">${escapeHtml(r['上限允许减少'])}</td>
                </tr>
            `}).join('');

            document.querySelector("#rhsRangeTable tbody").innerHTML = nutrientData.map(n => `
                <tr>
                    <td style="text-align:left; font-weight:500; border-right:2px solid #e2e8f0;">${escapeHtml(n['营养素'])}</td>
                    <td class="${getShadowPriceClass(n['下界影子价格'])}">${escapeHtml(n['下界影子价格'])}</td>
                    <td class="text-gray">${escapeHtml(n['下界允许增加'])}</td>
                    <td class="text-gray" style="border-right:1px solid #e2e8f0;">${escapeHtml(n['下界允许减少'])}</td>
                    <td class="${getShadowPriceClass(n['上界影子价格'])}">${escapeHtml(n['上界影子价格'])}</td>
                    <td class="text-gray">${escapeHtml(n['上界允许增加'])}</td>
                    <td class="text-gray">${escapeHtml(n['上界允许减少'])}</td>
                </tr>
            `).join('');

            renderToleranceBar(tolerance || {});
            document.getElementById('sensitivityPanel').classList.remove('hidden');
        }

        async function exportExcel() {
            if (ingredients.length === 0) return alert("没有数据可导出！");
            const btn = document.getElementById('exportBtn');
            btn.innerText = "生成中...";
            btn.disabled = true;
            try {
                const res = await fetch('/api/export', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(buildPayload())
                });
                if (res.ok) {
                    const blob = await res.blob();
                    let filename = "FKX配方分析报告.xlsx";
                    const cd = res.headers.get('Content-Disposition') || res.headers.get('content-disposition');
                    if (cd) {
                        const m = cd.match(/filename=\"?([^\";]+)\"?/i);
                        if (m && m[1]) filename = m[1];
                    }
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = filename;
                    document.body.appendChild(a);
                    a.click();
                    a.remove();
                    window.URL.revokeObjectURL(url);
                } else {
                    const text = await res.text();
                    alert("导出失败: " + text);
                }
            } catch (err) {
                alert("导出请求失败: " + err.message);
            } finally {
                btn.innerText = "导出 Excel";
                btn.disabled = false;
            }
        }

        function toggleAIModal() {
            const modal = document.getElementById('aiModal');
            const floatBall = document.getElementById('aiFloatBall');
            
            if (modal.classList.contains('hidden') && floatBall.classList.contains('hidden')) {
                showAIAnalysis();
            } else {
                closeAIModal();
            }
        }

        function closeAIModal() { 
            document.getElementById('aiModal').classList.add('hidden'); 
            document.getElementById('aiFloatBall').classList.add('hidden');
            document.getElementById('aiBtnText').innerText = "AI 深度解读";
        }

        function minimizeAIModal() {
            document.getElementById('aiModal').classList.add('hidden');
            document.getElementById('aiFloatBall').classList.remove('hidden');
            document.getElementById('aiBtnText').innerText = "AI 深度解读";
        }

        function restoreAIModal() {
            document.getElementById('aiModal').classList.remove('hidden');
            document.getElementById('aiFloatBall').classList.add('hidden');
            document.getElementById('aiBtnText').innerText = "关闭 AI 解读";
            const content = document.getElementById('aiContent');
            content.scrollTop = content.scrollHeight;
        }

        function setQuickQuestionsEnabled(enabled) {
            document.querySelectorAll('#quickQuestions button').forEach(b => b.disabled = !enabled);
        }

        function generateLocalAnalysis(result) {
            if (!result || result.status !== "success") {
                let msg = "### ⚠️ 模型不可行\n";
                if (result.infeasible_info && result.infeasible_info.conflicts) {
                    msg += "以下约束构成了冲突，请尝试放宽：\n";
                    result.infeasible_info.conflicts.forEach(c => {
                        msg += `- [${c['类型']}] **${c['名称']}** (${c['约束侧']}): ${c['诊断']}，射线乘子 ${c['射线乘子']}\n`;
                    });
                } else {
                    msg += "未能获取详细冲突信息，请检查输入数据是否合理。";
                }
                return msg;
            }

            let md = `### 📊 配方灵敏度深度分析\n`;
            md += `**当前最优成本**：<span style="color:#ea580c;font-weight:bold;font-size:16px;">${result.total_cost} 元/吨</span>\n\n`;

            let activeIngredients = (result.recipe || []).filter(r => Number(r['结果%']) > 0.0001);
            md += `#### 🌾 1. 配方构成\n`;
            if (activeIngredients.length > 0) {
                activeIngredients.sort((a,b) => Number(b['结果%']) - Number(a['结果%']));
                md += activeIngredients.map(r => `- **${r['原料名称']}**: ${r['结果%']}%`).join('\n') + '\n';
            } else {
                md += `无原料被使用。\n`;
            }
            md += `\n`;

            let activeNutrients = (result.nutrients || []).filter(n => {
                let lbDual = Number(n['下界影子价格']) || 0;
                let ubDual = Number(n['上界影子价格']) || 0;
                return Math.abs(lbDual) > 1e-4 || Math.abs(ubDual) > 1e-4;
            });

            md += `#### 📈 2. 核心受限营养素 (影子价格)\n`;
            if (activeNutrients.length > 0) {
                activeNutrients.sort((a, b) => {
                    let maxA = Math.max(Math.abs(Number(a['下界影子价格']) || 0), Math.abs(Number(a['上界影子价格']) || 0));
                    let maxB = Math.max(Math.abs(Number(b['下界影子价格']) || 0), Math.abs(Number(b['上界影子价格']) || 0));
                    return maxB - maxA;
                });
                activeNutrients.forEach(n => {
                    let lbDual = Number(n['下界影子价格']) || 0;
                    let ubDual = Number(n['上界影子价格']) || 0;
                    if (Math.abs(lbDual) > 1e-4) {
                        md += `- **${n['营养素']}** (当前${n['结果']}，紧贴下限${n['下限']})\n`;
                        md += `  - 影子价格：**${lbDual}**。若下限放宽 1 单位，成本可**降低 ${lbDual}** 元。\n`;
                        if (n['下界允许增加'] && n['下界允许增加'] !== '∞' && n['下界允许增加'] !== 'Infinity') {
                            md += `  - 放宽极限：最多可增加 ${n['下界允许增加']} 单位。\n`;
                        }
                    }
                    if (Math.abs(ubDual) > 1e-4) {
                        md += `- **${n['营养素']}** (当前${n['结果']}，紧贴上限${n['上限']})\n`;
                        md += `  - 影子价格：**${ubDual}**。若上限放宽 1 单位，成本可变化 **${Math.abs(ubDual)}** 元。\n`;
                        if (n['上界允许增加'] && n['上界允许增加'] !== '∞' && n['上界允许增加'] !== 'Infinity') {
                            md += `  - 放宽极限：最多可增加 ${n['上界允许增加']} 单位。\n`;
                        }
                    }
                });
            } else {
                md += `当前无由于营养素上下限直接卡死导致的额外成本。\n`;
            }
            md += `\n`;

            md += `#### 💰 3. 降本方向与原料灵敏度\n`;
            (result.recipe || []).forEach(r => {
                let usage = Number(r['结果%']);
                let rc = Number(r['递减成本']);
                if (usage > 0.0001 && Math.abs(rc) < 1e-4) {
                    md += `- **${r['原料名称']}** (用量${r['结果%']}%)：当前价格在 [${r['价格下限']}, ${r['价格上限']}] 区间内变动，不影响当前配方。\n`;
                }
            });

            let zeroIngredients = (result.recipe || []).filter(r => Number(r['结果%']) <= 0.0001 && r['价格上限'] !== '-');
            if (zeroIngredients.length > 0) {
                md += `\n> 💡 **替代/降本潜力**：以下原料未进入配方，若降价至特定区间，即可替代现有原料降本：\n`;
                zeroIngredients.forEach(ing => {
                    if (ing['价格上限'] !== '∞' && ing['价格上限'] !== '≈∞') {
                        md += `- **${ing['原料名称']}**：需降价至 **${ing['价格上限']}** 元以下。\n`;
                    }
                });
            }
            return md;
        }

        async function showAIAnalysis() {
            if (!lastSolveResult) {
                alert("请先点击下方【运行计算】按钮，获取求解结果后再请求 AI 解读！");
                return;
            }

            document.getElementById('aiBtnText').innerText = "关闭 AI 解读";

            const modal = document.getElementById('aiModal');
            const content = document.getElementById('aiContent');

            setQuickQuestionsEnabled(true);
            modal.classList.remove('hidden');
            document.getElementById('aiFloatBall').classList.add('hidden');
            content.innerHTML = '<div class="chat-ai" id="currentAiChat"></div>';

            const localAnalysis = generateLocalAnalysis(lastSolveResult);
            document.getElementById('currentAiChat').innerHTML = marked.parse(localAnalysis);

            generateCoreContext(lastSolveResult);
        }

        async function reAnalyze() {
            if (!lastSolveResult) return;
            await showAIAnalysis();
        }

        function askQuick(text) {
            const input = document.getElementById('aiInput');
            input.value = text;
            sendAIChat();
        }

        function handleEnter(event) {
            if (event.key === "Enter") {
                event.preventDefault();
                sendAIChat();
            }
        }

        function getInstantReply(userMsg) {
            if (!lastSolveResult) return null;
            const q = userMsg.toLowerCase();

            if (q.includes('降本') || q.includes('降低成本') || q.includes('优先调整') || q.includes('进一步')) {
                let reply = "**💡 降本建议（基于精确灵敏度计算）：**\n\n";
                if (lastSolveResult.status !== "success") return "模型当前不可行，无法提供降本建议。请先解决可行性问题。";

                let topNut = (lastSolveResult.nutrients || []).filter(n => {
                    return Math.abs(Number(n['下界影子价格'])) > 0.1 || Math.abs(Number(n['上界影子价格'])) > 0.1;
                }).sort((a, b) => {
                    let maxA = Math.max(Math.abs(Number(a['下界影子价格'])), Math.abs(Number(a['上界影子价格'])));
                    let maxB = Math.max(Math.abs(Number(b['下界影子价格'])), Math.abs(Number(b['上界影子价格'])));
                    return maxB - maxA;
                })[0];

                if (topNut) {
                    let lbDual = Number(topNut['下界影子价格']);
                    let ubDual = Number(topNut['上界影子价格']);
                    if (Math.abs(lbDual) > Math.abs(ubDual)) {
                        reply += `- **放宽营养素限制**：当前成本主要受限于 **${topNut['营养素']}** 的下限（影子价格：${lbDual}）。若将其下限放宽 1 单位，成本可**降低 ${lbDual}** 元/吨。\n`;
                    } else {
                        reply += `- **放宽营养素限制**：当前成本主要受限于 **${topNut['营养素']}** 的上限（影子价格：${ubDual}）。若将其上限提升 1 单位，成本可**降低 ${Math.abs(ubDual)}** 元/吨。\n`;
                    }
                } else {
                    reply += `- 当前无强约束卡脖子（所有影子价格接近 0），配方已达极值，通过调整营养素限制很难再降本。\n`;
                }

                let potentialIngs = (lastSolveResult.recipe || []).filter(r => Number(r['结果%']) <= 0 && r['价格上限'] !== '-' && r['价格上限'] !== '∞' && r['价格上限'] !== '≈∞');
                if (potentialIngs.length > 0) {
                    potentialIngs.sort((a,b) => Number(a['价格上限']) - Number(b['价格上限']));
                    reply += `- **引入替代原料**：以下原料当前未进入配方，若降价即可替代降本：\n`;
                    potentialIngs.slice(0, 3).forEach(ing => {
                        reply += `  - **${ing['原料名称']}**：需降价至 **${ing['价格上限']}** 元以下。\n`;
                    });
                }
                return reply;
            }

            if (q.includes('影子价格')) {
                let reply = "**💡 影子价格通俗解释：**\n\n";
                reply += "影子价格代表了**“卡脖子”约束的破解价值**。\n";
                let exampleNut = (lastSolveResult.nutrients || []).find(n => Math.abs(Number(n['下界影子价格'])) > 0.1);
                if (exampleNut) {
                    let dual = Number(exampleNut['下界影子价格']);
                    reply += `- 举例：当前配方中，**${exampleNut['营养素']}** 的下限卡住了成本，其影子价格为 **${dual}**。\n`;
                    reply += `- 这意味着，如果你能通过调整配方或添加剂，把该营养素的**下限标准放宽 1 个单位**，总成本就能**下降 ${dual} 元**。\n`;
                    reply += `- 如果影子价格为 0，说明该指标未卡死，放宽它不会省钱。`;
                } else {
                    reply += "- 当前配方中，主要营养指标均未达到卡脖子状态（影子价格接近 0），因此放宽或收紧指标对成本影响极小。";
                }
                return reply;
            }

            if (q.includes('为0') || q.includes('为零') || q.includes('没用')) {
                let zeroIngs = (lastSolveResult.recipe || []).filter(r => Number(r['结果%']) <= 0 && Number(r['递减成本']) > 0);
                if (zeroIngs.length > 0) {
                    let reply = "**💡 为何这些原料用量为 0？**\n\n";
                    reply += "因为它们的**性价比不够高**（递减成本 > 0），在当前限制下强行使用会增加成本：\n";
                    zeroIngs.slice(0, 5).forEach(ing => {
                        reply += `- **${ing['原料名称']}**：需降价至 **${ing['价格上限']}** 元以下，或者提升其营养价值，才能进入配方。\n`;
                    });
                    return reply;
                }
                return "当前所有允许使用的原料均已分配了用量。未使用的原料价格过高或营养价值低，被系统自动淘汰。";
            }

            if (q.includes('不可行') || q.includes('修复')) {
                if (lastSolveResult.status === "success") {
                    return "当前模型是**可行**的，并且已找到最优解，无需修复。";
                }
                let info = lastSolveResult.infeasible_info || {};
                let conflicts = info.conflicts || [];
                if (conflicts.length > 0) {
                    let reply = "**💡 不可行修复顺序建议：**\n\n";
                    reply += "系统检测到以下约束互相冲突（对偶射线乘子非零）：\n";
                    conflicts.forEach(c => {
                        reply += `- [${c['类型']}] **${c['名称']}** (${c['约束侧']}): ${c['诊断']}\n`;
                    });
                    reply += "\n**建议优先尝试：**\n1. 放宽上述营养素的上/下限。\n2. 提高相关原料的用量上限或降低下限。";
                    return reply;
                }
                return "模型不可行，但未能获取具体冲突项。请检查原料的用量上下限是否矛盾，或营养素的范围是否过于苛刻。";
            }

            return null;
        }

        async function fetchStream(url, body, chatDiv) {
            const res = await fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body)
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);

            const reader = res.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let accumulatedText = "";
            let buffer = "";

            let isRendering = false;
            const render = () => {
                if (!isRendering) return;
                chatDiv.innerHTML = marked.parse(accumulatedText) + '<span class="cursor-blink"></span>';
                document.getElementById('aiContent').scrollTop = document.getElementById('aiContent').scrollHeight;
                requestAnimationFrame(render);
            };

            isRendering = true;
            requestAnimationFrame(render);

            try {
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\n');
                    buffer = lines.pop();

                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const dataStr = line.slice(6).trim();
                            if (dataStr === '[DONE]') continue;
                            try {
                                const data = JSON.parse(dataStr);
                                if (data.error) throw new Error(data.error);
                                if (data.content) {
                                    accumulatedText += data.content;
                                }
                            } catch (e) {
                                console.warn("忽略解析失败的 chunk", e);
                            }
                        }
                    }
                }
            } finally {
                isRendering = false;
                reader.releaseLock();
                chatDiv.innerHTML = marked.parse(accumulatedText);
            }
            return accumulatedText;
        }

        async function sendAIChat() {
            const inputEl = document.getElementById('aiInput');
            const sendBtn = document.getElementById('aiSendBtn');
            const content = document.getElementById('aiContent');
            const userMsg = inputEl.value.trim();

            if (!userMsg) return;
            if (!lastSolveResult) { alert("请先运行计算，获取求解结果后再提问。"); return; }

            inputEl.value = '';
            setQuickQuestionsEnabled(false);

            content.insertAdjacentHTML('beforeend', `<div class="chat-user">${escapeHtml(userMsg)}</div>`);

            const chatDivId = `chat-ai-${Date.now()}`;
            content.insertAdjacentHTML('beforeend', `<div class="chat-ai" id="${chatDivId}"></div>`);
            const chatDiv = document.getElementById(chatDivId);
            content.scrollTop = content.scrollHeight;

            const localReply = getInstantReply(userMsg);
            if (localReply) {
                chatDiv.innerHTML = marked.parse(localReply);
                setQuickQuestionsEnabled(true);
                return;
            }

            inputEl.disabled = true;
            sendBtn.disabled = true;
            sendBtn.innerText = "思考中...";

            try {
                const messages = [
                    { role: "system", content: AI_CHAT_SYSTEM_PROMPT },
                    { role: "user", content: coreContextPrompt + "\n问题：" + userMsg }
                ];

                // 获取前端输入的 API Key，如果用户没填则传 null
                const customKey = document.getElementById('apiKeyInput').value.trim();

                await fetchStream('/api/ai-chat-stream', {
                    messages: messages,
                    api_key: customKey || null
                }, chatDiv);

                setQuickQuestionsEnabled(true);
            } catch (err) {
                chatDiv.innerHTML = `<div class="msg-box">❌ 发送失败：${escapeHtml(err.message)}</div>`;
            } finally {
                inputEl.disabled = false;
                sendBtn.disabled = false;
                sendBtn.innerText = "发送";
                inputEl.focus();
                content.scrollTop = content.scrollHeight;
            }
        }
    </script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)