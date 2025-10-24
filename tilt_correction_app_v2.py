import streamlit as st
import numpy as np
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

# --- 1. ユーティリティ関数群 ---

def normalize_strike_input(strike_input):
    """
    NxxE (+0 to +90) または NxxW (-90 to -0) の入力を
    360°アジマス (0-360) に変換する。
    """
    if 0 <= strike_input <= 90:
        return strike_input
    elif -90 <= strike_input < 0:
        return 360 + strike_input
    else:
        raise ValueError("走向は -90° (N90W) から +90° (N90E) の範囲で入力してください。")


def strike_dip_to_dip_direction(strike_input, dip_angle, quadrant_NS):
    """
    NxxE/W形式の走向と傾斜角、傾斜方位(N/S)から、傾斜方向と傾斜角を返す。
    """
    if not (0 <= dip_angle <= 90):
        raise ValueError("傾斜角は0°から90°の間で入力してください。")
    
    strike_azim = normalize_strike_input(strike_input)
        
    D_ang = np.deg2rad(dip_angle)
    
    D_dir_A = (strike_azim + 90) % 360
    D_dir_B = (strike_azim - 90) % 360
    
    def get_quadrant_NS(angle):
        angle = angle % 360
        if 270 < angle <= 360 or 0 <= angle < 90: return "N" 
        else: return "S" 

    if get_quadrant_NS(D_dir_A) == quadrant_NS:
        D_dir = D_dir_A
    elif get_quadrant_NS(D_dir_B) == quadrant_NS:
        D_dir = D_dir_B
    else:
        raise ValueError(f"傾斜方位 '{quadrant_NS}' と走向 {strike_input}° が矛盾しています。入力値を確認してください。")

    return np.deg2rad(D_dir), D_ang

def dir_dip_to_normal(D_dir_rad, D_ang_rad):
    nx = -np.sin(D_ang_rad) * np.sin(D_dir_rad)
    ny = -np.sin(D_ang_rad) * np.cos(D_dir_rad)
    nz = np.cos(D_ang_rad)
    return np.array([nx, ny, nz])

def normal_to_dir_dip(n_vec):
    D_ang_rad = np.arccos(n_vec[2])
    D_dir_rad = np.arctan2(-n_vec[0], -n_vec[1])
    D_ang_final = np.rad2deg(D_ang_rad)
    D_dir_final = np.rad2deg(D_dir_rad)
    if D_dir_final < 0:
        D_dir_final += 360
    return D_dir_final, D_ang_final

def dir_dip_to_strike_dip_format(D_dir, D_ang):
    """
    傾斜方向と傾斜角から、慣用的な走向 (NxxE/W) と 傾斜・傾斜方位 (xx°Q) に変換。
    走向は常にNから始まる形式で出力する。
    """
    dip = D_ang
    
    if 0 <= D_dir < 90: quadrant = "NE"
    elif 90 <= D_dir < 180: quadrant = "SE"
    elif 180 <= D_dir < 270: quadrant = "SW"
    else: quadrant = "NW"
        
    strike_azim_A = (D_dir + 90) % 360
    strike_azim_B = (D_dir - 90) % 360
    
    # 0°～180°の範囲を代表走向として選択（北半球基準）
    is_A_north_half = 0 <= strike_azim_A <= 180
    is_B_north_half = 0 <= strike_azim_B <= 180

    if is_A_north_half:
        final_azim = strike_azim_A
    elif is_B_north_half:
        final_azim = strike_azim_B
    else:
        # 両方とも南半球の場合、180°に近い方を選択
        if abs(strike_azim_A - 180) < abs(strike_azim_B - 180):
             final_azim = strike_azim_A
        else:
             final_azim = strike_azim_B

    # NxxE/NxxW 形式に変換（常にNから始まる）
    if 0 <= final_azim <= 90:
        strike_format = f"N{final_azim:.1f}E"
    elif 90 < final_azim <= 180:
        # 90°～180°の範囲は N(180-azim)W として表現
        strike_format = f"N{180 - final_azim:.1f}W"
    elif 180 < final_azim <= 270:
        # 180°～270°の範囲は N(azim-180)W として表現
        strike_format = f"N{final_azim - 180:.1f}W"
    else: # 270 < final_azim < 360
        # 270°～360°の範囲は N(360-azim)E として表現
        strike_format = f"N{360 - final_azim:.1f}E"
            
    dip_format = f"{dip:.1f}°{quadrant}"
    return strike_format, dip_format

def perform_tilt_correction(S_bed_input, D_ang_bed, Q_bed, S_xla_input, D_ang_xla, Q_xla):
    
    D_dir_bed, D_ang_bed_rad = strike_dip_to_dip_direction(S_bed_input, D_ang_bed, Q_bed)
    D_dir_xla, D_ang_xla_rad = strike_dip_to_dip_direction(S_xla_input, D_ang_xla, Q_xla)
    n_bed = dir_dip_to_normal(D_dir_bed, D_ang_bed_rad)
    n_xla = dir_dip_to_normal(D_dir_xla, D_ang_xla_rad)

    theta = D_ang_bed_rad 
    z_vec = np.array([0, 0, 1])
    a = np.cross(n_bed, z_vec)
    
    if np.linalg.norm(a) < 1e-6:
        st.warning("地層が水平（傾斜角 0°）であるため、補正は不要です。")
        return dir_dip_to_strike_dip_format(np.rad2deg(D_dir_xla), np.rad2deg(D_ang_xla)) + (0, 0, "", "")

    a = a / np.linalg.norm(a) 

    I = np.identity(3)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = I + np.sin(theta) * K + (1 - np.cos(theta)) * np.dot(K, K)

    n_xla_prime = np.dot(R, n_xla)

    D_dir_final, D_ang_final = normal_to_dir_dip(n_xla_prime)
    S_final_format, D_final_format = dir_dip_to_strike_dip_format(D_dir_final, D_ang_final)

    paleocurrent_A_dir = (D_dir_final + 90) % 360
    paleocurrent_B_dir = (D_dir_final - 90) % 360
    S_pc_A, _ = dir_dip_to_strike_dip_format(paleocurrent_A_dir, 90) 
    S_pc_B, _ = dir_dip_to_strike_dip_format(paleocurrent_B_dir, 90)

    return S_final_format, D_final_format, paleocurrent_A_dir, paleocurrent_B_dir, S_pc_A, S_pc_B

# --- 2. Streamlit UI部分 ---

st.set_page_config(layout="wide")
st.title("🪨 地層復元計算機 (クロスラミナの古流向復元)")
st.markdown("地殻変動で傾いた**クロスラミナ**などの向きを、堆積時の状態に戻す計算を行います。")

st.info("💡 **走向の入力方法:** 北から東向き (NXXE) はプラス (+) で、北から西向き (NXXW) はマイナス (-) で入力してください。**傾斜方位**は、**北寄り ($\text{N}$) か南寄り ($\text{S}$)**のどちらかを選択してください。")

# 入力フォーム
st.header("1. 地層（層理面）の現在の向き (回転軸の決定に使用)")
col1, col2, col3 = st.columns(3)
S_bed_input = col1.number_input("走向 (Strike, ° N±XX)", min_value=-90.0, max_value=90.0, value=20.0, format="%.1f", key="S_bed")
D_ang_bed = col2.number_input("傾斜角 (Dip, °)", min_value=0.0, max_value=90.0, value=30.0, format="%.1f", key="D_ang_bed")
Q_bed = col3.selectbox("傾斜方位 (N/S)", ["N", "S"], index=1, key="Q_bed")

st.header("2. クロスラミナ（古い別の構造）の現在の向き (補正対象)")
col4, col5, col6 = st.columns(3)
S_xla_input = col4.number_input("走向 (Strike, ° N±XX)", min_value=-90.0, max_value=90.0, value=-30.0, format="%.1f", key="S_xla")
D_ang_xla = col5.number_input("傾斜角 (Dip, °)", min_value=0.0, max_value=90.0, value=40.0, format="%.1f", key="D_ang_xla")
Q_xla = col6.selectbox("傾斜方位 (N/S)", ["N", "S"], index=1, key="Q_xla")

st.divider()

if st.button("🚀 補正計算を実行", use_container_width=True, type="primary"):
    try:
        S_final, D_final, pc_A_dir, pc_B_dir, S_pc_A, S_pc_B = perform_tilt_correction(
            S_bed_input, D_ang_bed, Q_bed, S_xla_input, D_ang_xla, Q_xla
        )
        
        st.header("✅ 3. 補正結果（堆積時のクロスラミナの向き）")
        st.markdown(f"**地殻変動前のクロスラミナの向きは...**")
        st.success(f"**走向: {S_final}**")
        st.success(f"**傾斜: {D_final}**")
        
        st.header("💡 古流向（Paleocurrent Direction）の候補")
        st.info(f"候補1: **{pc_A_dir:.1f}°** (走向 {S_pc_A} に垂直な方向)")
        st.info(f"候補2: **{pc_B_dir:.1f}°** (走向 {S_pc_B} に垂直な方向)")
        st.caption("古流向の決定には、野外でのクロスラミナの切り合いや地層の上下判定（トップ・ボトム）が必要です。")

    except ValueError as e:
        st.error(f"入力エラー: {e}")
    except Exception as e:
        st.error(f"計算中に予期せぬエラーが発生しました。入力値を確認してください: {e}")
