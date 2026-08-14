import requests
import pandas as pd


def get_open_meteo_history(latitude, longitude):
    """
    Lấy khoảng 30 giờ dữ liệu gần nhất từ Open-Meteo.
    Sau đó merge Air Quality + Weather thành đúng schema
    giống dataset dùng để train model.
    """

    # =====================================================
    # 1. AIR QUALITY
    # =====================================================

    air_url = "https://air-quality-api.open-meteo.com/v1/air-quality"

    air_params = {
        "latitude": latitude,
        "longitude": longitude,

        "hourly": ",".join([
            "pm10",
            "pm2_5",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "ozone",
            "sulphur_dioxide",
            "us_aqi",
            "uv_index"
        ]),

        # Model cần lag đến 24h.
        # Lấy 30h để dư ra một chút.
        "past_hours": 30,

        # Chỉ cần thêm một timestep gần hiện tại.
        "forecast_hours": 1,

        "timezone": "Asia/Ho_Chi_Minh",

        # TP.HCM dùng CAMS Global.
        "domains": "cams_global"
    }

    air_response = requests.get(
        air_url,
        params=air_params,
        timeout=30
    )

    air_response.raise_for_status()

    air_data = air_response.json()

    air_df = pd.DataFrame({
        "time": air_data["hourly"]["time"],
        "PM10": air_data["hourly"]["pm10"],
        "PM2.5": air_data["hourly"]["pm2_5"],
        "CO": air_data["hourly"]["carbon_monoxide"],
        "NO2": air_data["hourly"]["nitrogen_dioxide"],
        "O3": air_data["hourly"]["ozone"],
        "SO2": air_data["hourly"]["sulphur_dioxide"],
        "AQI": air_data["hourly"]["us_aqi"],
        "UV": air_data["hourly"]["uv_index"],
    })


    # =====================================================
    # 2. WEATHER
    # =====================================================

    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_params = {
        "latitude": latitude,
        "longitude": longitude,

        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "rain",
            "wind_speed_10m",
            "wind_direction_10m"
        ]),

        "past_hours": 30,
        "forecast_hours": 1,
        "timezone": "Asia/Ho_Chi_Minh"
    }

    weather_response = requests.get(
        weather_url,
        params=weather_params,
        timeout=30
    )

    weather_response.raise_for_status()

    weather_data = weather_response.json()

    weather_df = pd.DataFrame({
        "time": weather_data["hourly"]["time"],
        "Temperature": weather_data["hourly"]["temperature_2m"],
        "Humidity": weather_data["hourly"]["relative_humidity_2m"],
        "Rain": weather_data["hourly"]["rain"],
        "Wind_Speed": weather_data["hourly"]["wind_speed_10m"],
        "Wind_Dir": weather_data["hourly"]["wind_direction_10m"],
    })


    # =====================================================
    # 3. MERGE THEO TIME
    # =====================================================

    df = pd.merge(
        air_df,
        weather_df,
        on="time",
        how="inner"
    )

    df["time"] = pd.to_datetime(df["time"])

    df = df.sort_values("time").reset_index(drop=True)

    if len(df) < 25:
        raise ValueError(
            f"Open-Meteo chỉ trả về {len(df)} dòng. "
            "Model cần ít nhất 25 giờ dữ liệu."
        )

    return df
