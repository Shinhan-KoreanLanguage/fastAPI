"""환경설정. .env 파일의 값을 읽어 들입니다.

스프링에서 application.yml 로 설정을 관리하듯, 파이썬에서는 보통
pydantic-settings 로 .env 값을 읽어 이 Settings 객체 하나로 관리합니다.
기능별 설정값(예: 게임 점수 가중치 등)은 각 기능을 만들 때 여기에 추가하세요.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # 앱 기본 정보
    app_name: str = "Pronunciation AI Service"
    api_v1_prefix: str = "/api/v1"

    # CORS 허용 출처. 스프링 서버 주소를 넣으세요. 여러 개면 콤마로 구분.
    #   예) CORS_ORIGINS=http://localhost:8080,http://localhost:3000
    cors_origins: str = "*"

    # 스프링부트만 이 서버를 호출하도록 막을 때 쓰는 공유 키 (선택, 비우면 검사 안 함)
    service_api_key: str | None = None

    # 원어민 발음 랜드마크를 저장할 MySQL 접속 정보 (SQLAlchemy 접속 문자열).
    #   예) mysql+pymysql://사용자명:비밀번호@localhost:3306/pronunciation_ai
    database_url: str = "mysql+pymysql://root:password@localhost:3306/pronunciation_ai"

    # 통합 발음 정확도 가중치 (STT 정확도 + MediaPipe 입모양 정확도 = 1.0).
    # 실측 데이터에 따라 조정 가능하도록 설정값으로 분리 (기본값: STT 0.7 + MediaPipe 0.3)
    stt_weight: float = 0.7
    mediapipe_weight: float = 0.3

    # 입모양 정확도 채점 민감도 (지수 감쇠 상수). 값이 클수록 같은 오차에도
    # 점수가 더 가파르게 떨어진다. 채점이 너무 박하면 이 값을 낮추세요.
    # mediapipe_service의 비교 대상이 원본 좌표(80차원)에서 open_ratio/aspect_ratio
    # 비율 특징(2차원)으로 바뀌면서 avg_distance 값 자체가 훨씬 작아졌다. 기존
    # 좌표 기준으로 튜닝된 값(예: 0.8)을 그대로 쓰면 거의 모든 입력이 고득점으로
    # 나오니, 이 스케일에 맞춰 다시 튜닝해야 한다.
    # 8.0으로는 실제 발음이 정확한 시도도 입모양 점수가 50% 안팎까지 떨어져
    # 합격선(85%)을 못 넘기는 경우가 있어 4.0으로 완화함 (실측 기준 49% -> 70%대).
    mouth_accuracy_decay: float = 4.0

    # 통합 발음 정확도가 이 값 이상이면 "맞은 것"으로 판정 (게임 점수 합격선)
    pass_threshold: float = 80.0

    # 억양(피치) 유사도 채점 민감도 (지수 감쇠 상수, 단위는 세미톤 기준 평균 오차).
    # pitch_accuracy는 final_accuracy/is_correct 판정에 반영되지 않는 참고
    # 지표(VIZ-001 음성 시각화)라 mouth_accuracy_decay와 별도로 관리한다.
    pitch_similarity_decay: float = 0.3

    # 오차 구간 하이라이트 임계값 (세미톤). 사용자-원어민 피치 오차가 이 값을
    # 넘는 구간을 FUR-010 하이라이트 구간으로 표시한다.
    pitch_error_threshold_semitone: float = 2.0

    # 두 피치 시퀀스 길이 비율이 이 값을 넘으면(예: 발화가 통째로 누락됨)
    # 정상적인 시간축 정렬이 불가능하다고 보고 비교를 생략한다 (FUR-010 5번 요구사항).
    pitch_length_mismatch_ratio: float = 3.0

    # 입모양(MediaPipe) 분석 시 초당 처리할 최대 프레임 수. 원본 fps 그대로 다 돌리면
    # (예: 30fps 2초 영상 = 60프레임) CPU 환경에서 프레임당 수백 ms씩 걸려 체감 지연이
    # 크다. 입모양 변화는 10fps 정도로도 DTW 비교에 충분해, 이 값으로 다운샘플링해서
    # 처리 프레임 수 자체를 줄인다 (원본 fps보다 크면 다운샘플링 없이 그대로 처리).
    mediapipe_target_fps: float = 10.0

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# 앱 전체에서 이 settings 하나를 import 해서 사용합니다.
settings = Settings()
