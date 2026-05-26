import streamlit as st
import pandas as pd
import joblib
import os

# 웹 페이지 설정 (가장 먼저 실행되어야 합니다)
st.set_page_config(page_title="스마트팜 예측", layout="centered")

# 1. 모델 불러오기 안전장치
@st.cache_resource
def load_model():
    model_path = "tomato_model.pkl"
    # 파일이 진짜 존재하는지 확인
    if not os.path.exists(model_path):
        st.error(f"❌ '{model_path}' 파일을 찾을 수 없습니다. 현재 폴더 위치를 확인하세요.")
        return None
    try:
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"❌ 모델을 로드하는 중 에러가 발생했습니다: {e}")
        return None

# 모델 로드 실행
rf_model = load_model()

# 2. 웹 앱 UI 구성 (모델 로드가 정상일 때만 아래 UI를 그립니다)
if rf_model is not None:
    st.title("🌱 스마트팜 착과율 예측 시스템")
    st.markdown("내부 온도, 습도, 지온을 입력하여 예상 착과율을 확인하세요.")
    st.divider()

    st.subheader("📊 환경 데이터 입력")

    col1, col2, col3 = st.columns(3)

    with col1:
        temp = st.number_input("내부온도 (°C)", value=25.0, step=0.1, format="%.1f")

    with col2:
        humidity = st.number_input("내부습도 (%)", value=60.0, step=0.1, format="%.1f")

    with col3:
        soil_temp = st.number_input("지온 (°C)", value=18.0, step=0.1, format="%.1f")

    st.divider()

    if st.button("🚀 착과율 예측하기", type="primary"):
        # 입력 데이터를 DataFrame으로 변환
        input_data = pd.DataFrame([[temp, humidity, soil_temp]], columns=['내부온도', '내부습도', '지온'])
        
        try:
            # 예측 수행
            predicted = rf_model.predict(input_data)
            
            # 결과 출력
            st.subheader("🔮 예측 결과")
            st.metric(label="예측 착과율", value=f"{predicted[0]:.1f}%")
            
            if predicted[0] >= 70:
                st.success("착과에 아주 좋은 환경 조건입니다! 👍")
            elif predicted[0] >= 40:
                st.warning("보통 수준의 착과율입니다. 환경 관리에 유의하세요. ⚠️")
            else:
                st.error("착과율이 낮을 것으로 예상됩니다. 환경 설정을 조정해보세요. 🚨")
        except Exception as e:
            st.error(f"⚡ 예측 진행 중 오류가 발생했습니다: {e}")
else:
    st.warning("⚠️ 모델이 준비되지 않아 화면을 표시할 수 없습니다.")