import { Request, Response } from 'express'
import axios from 'axios'

const PYTHON_AI_SERVER =
    process.env.PYTHON_SERVER_URL ||
    'http://127.0.0.1:8000'

export const predictAqiController = async (
    req: Request,
    res: Response
) => {

    // Frontend chỉ cần gửi tọa độ
    const { latitude, longitude } = req.body

    if (latitude === undefined || longitude === undefined) {
        return res.status(400).json({
            status: 'error',
            message: 'Thiếu latitude hoặc longitude'
        })
    }

    console.log('Node.js đang gọi FastAPI AI Service...')
    console.log(
        `📍 Location: ${latitude}, ${longitude}`
    )

    try {

        const response = await axios.get(
            `${PYTHON_AI_SERVER}/predict-live`,
            {
                params: {
                    latitude,
                    longitude
                },

                // tránh treo request quá lâu
                timeout: 30000
            }
        )

        // FastAPI trả gì thì Node trả lại cho frontend
        return res.status(200).json(
            response.data
        )

    } catch (error: any) {

        const statusCode =
            error.response?.status || 500

        const safeErrorMessage =
            error.response?.data ||
            error.message ||
            'Lỗi không xác định'

        console.error(
            'Lỗi khi gọi FastAPI:',
            safeErrorMessage
        )

        return res.status(statusCode).json({
            status: 'error',
            message: 'Không thể dự báo AQI',
            detail: safeErrorMessage
        })
    }
}

export const chatController = async (
    req: Request,
    res: Response
) => {

    const { message } = req.body

    if (!message) {
        return res.status(400).json({
            status: 'error',
            message: 'Thiếu nội dung câu hỏi'
        })
    }

    try {

        const response = await axios.post(
            `${PYTHON_AI_SERVER}/chat`,
            {
                message
            },
            {
                timeout: 120000
            }
        )

        return res.json(
            response.data
        )

    } catch (error: any) {

        const detail =
            error.response?.data ||
            error.message ||
            'Lỗi không xác định'

        console.error(
            'Lỗi chatbot AI:',
            detail
        )

        return res.status(500).json({
            status: 'error',
            message: 'Không thể gọi chatbot AI',
            detail
        })
    }
}