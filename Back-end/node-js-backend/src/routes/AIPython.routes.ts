import { Router } from "express"

import {
    getWeatherController,
    predictAqiController
} from "~/controllers/ai.controllers"

import {
    getWeatherController,
    predictAqiController,
    chatController
} from "~/controllers/ai.controllers"

import { wraperAsync } from "~/utils/handler"


const aiRouter = Router()


/*
path: /ai/weather
method: GET
description: Lấy dữ liệu thời tiết
*/
aiRouter.get(
    '/weather',
    wraperAsync(getWeatherController)
)


/*
path: /ai/predict

method: POST

body:
{
    "latitude": 10.8231,
    "longitude": 106.6297
}

description:
Node.js gọi FastAPI AI microservice để dự đoán AQI sau 3 giờ.
*/
aiRouter.post(
    '/predict',
    wraperAsync(predictAqiController)
)

aiRouter.post(
    '/chat',
    wraperAsync(chatController)
)


export default aiRouter