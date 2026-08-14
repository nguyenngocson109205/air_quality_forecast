const API_BASE_URL = 'http://localhost:4000/ai'

let aiChartInstance = null


async function runPredictionProcess() {

    const statusBadge =
        document.getElementById('statusBadge')

    statusBadge.innerText = 'Đang dự báo...'
    statusBadge.className =
        'badge bg-warning text-dark border rounded-pill px-3'

    try {

        // Tạm dùng tọa độ TP.HCM
        const latitude = 10.8231
        const longitude = 106.6297

        console.log('Đang gọi Node.js backend...')

        const response = await fetch(
            `${API_BASE_URL}/predict`,
            {
                method: 'POST',

                headers: {
                    'Content-Type': 'application/json'
                },

                body: JSON.stringify({
                    latitude,
                    longitude
                })
            }
        )


        if (!response.ok) {

            const errorData =
                await response.json()

            throw new Error(
                JSON.stringify(errorData)
            )
        }


        const data =
            await response.json()


        console.log(
            'Kết quả từ backend:',
            data
        )


        // 12 giờ AQI thực tế
        const history =
            data.history


        // 5 giờ AQI dự báo
        const forecast =
            data.forecast


        const labels = []
        const actualData = []
        const predictData = []


        // Đưa 12 giờ quá khứ vào chart
        history.forEach((item, index) => {

            const date =
                new Date(item.time)

            const hour =
                date.getHours()
                    .toString()
                    .padStart(2, '0')

            labels.push(
                index === history.length - 1
                    ? `Hiện tại (${hour}h)`
                    : `${hour}h`
            )

            actualData.push(
                item.aqi
            )

            predictData.push(
                null
            )
        })


        // Nối đường dự báo với điểm hiện tại
        const currentAQI =
            history[
                history.length - 1
            ].aqi

        predictData[
            predictData.length - 1
        ] = currentAQI


        // Thêm +1h tới +5h
        forecast.forEach(item => {

            const date =
                new Date(item.time)

            const hour =
                date.getHours()
                    .toString()
                    .padStart(2, '0')

            labels.push(
                `+${item.hours_ahead}h (${hour}h)`
            )

            actualData.push(
                null
            )

            predictData.push(
                item.aqi
            )
        })


        renderChart(
            labels,
            actualData,
            predictData
        )


        updatePredictionInfo(
            data
        )


        updateMetrics()


        statusBadge.innerText =
            'Dự báo hoàn tất ✓'

        statusBadge.className =
            'badge bg-success-subtle text-success border border-success-subtle rounded-pill px-3'


    } catch (error) {

        console.error(
            'Lỗi:',
            error
        )

        statusBadge.innerText =
            'Lỗi khi dự báo!'

        statusBadge.className =
            'badge bg-danger text-white border rounded-pill px-3'
    }
}


function renderChart(
    labels,
    actualData,
    predictData
) {

    const ctx =
        document
            .getElementById(
                'aiForecastChart'
            )
            .getContext('2d')


    if (aiChartInstance) {
        aiChartInstance.destroy()
    }


    aiChartInstance =
        new Chart(ctx, {

            type: 'line',

            data: {

                labels: labels,

                datasets: [

                    {
                        label:
                            'AQI thực tế 12 giờ',

                        data:
                            actualData,

                        borderColor:
                            '#6c757d',

                        backgroundColor:
                            'rgba(108,117,125,0.10)',

                        borderWidth: 3,

                        tension: 0.3,

                        fill: true,

                        pointRadius: 3
                    },

                    {
                        label:
                            'AQI dự báo 5 giờ',

                        data:
                            predictData,

                        borderColor:
                            '#fd7e14',

                        backgroundColor:
                            'rgba(253,126,20,0.10)',

                        borderWidth: 3,

                        borderDash: [
                            6,
                            5
                        ],

                        tension: 0.3,

                        fill: true,

                        pointRadius: 4,

                        pointBackgroundColor:
                            '#ffffff',

                        pointBorderColor:
                            '#fd7e14',

                        pointBorderWidth: 2
                    }
                ]
            },


            options: {

                responsive: true,

                maintainAspectRatio: false,

                interaction: {
                    mode: 'index',
                    intersect: false
                },

                plugins: {

                    legend: {
                        position: 'top'
                    },

                    tooltip: {

                        callbacks: {

                            label: function(context) {

                                if (
                                    context.raw === null
                                ) {
                                    return null
                                }

                                return (
                                    `${context.dataset.label}: ` +
                                    `${context.raw.toFixed(2)} AQI`
                                )
                            }
                        }
                    }
                },


                scales: {

                    x: {

                        grid: {
                            display: false
                        }
                    },


                    y: {

                        beginAtZero: false,

                        title: {
                            display: true,
                            text: 'AQI'
                        }
                    }
                }
            }
        })
}


function updatePredictionInfo(data) {

    const insightEl =
        document.getElementById(
            'aiInsight'
        )

    if (!insightEl) {
        return
    }


    const current =
        data.current


    const lastForecast =
        data.forecast[
            data.forecast.length - 1
        ]


    const forecastRows =
        data.forecast
            .map(item => {

                return `
                    <div class="d-flex justify-content-between">
                        <span>
                            +${item.hours_ahead}h
                        </span>

                        <strong>
                            ${item.aqi.toFixed(2)} AQI
                        </strong>
                    </div>
                `
            })
            .join('')


    insightEl.innerHTML = `

        <div class="mb-2">

            <strong>
                AQI hiện tại:
            </strong>

            ${current.aqi.toFixed(2)}

            <span class="text-muted">
                (${current.category})
            </span>

        </div>


        <div class="mb-2">

            ${forecastRows}

        </div>


        <div
            style="
                border-top: 1px dashed #ccc;
                padding-top: 8px;
                margin-top: 8px;
            "
        >

            <strong>
                Sau 5 giờ:
            </strong>

            ${lastForecast.aqi.toFixed(2)} AQI

            <span class="text-muted">
                (${lastForecast.category})
            </span>

        </div>


        <div class="mt-2">

            Model:
            <strong>
                ${data.model.toUpperCase()}
            </strong>

        </div>
    `
}


function updateMetrics() {

    // Metric của model +5h
    const metrics = {
        rmse: 4.0224,
        mae: 2.2455,
        r2: 0.9744
    }


    const rmse =
        document.getElementById(
            'valRMSE'
        )

    const mae =
        document.getElementById(
            'valMAE'
        )

    const r2 =
        document.getElementById(
            'valR2'
        )


    if (rmse) {
        rmse.innerText =
            metrics.rmse.toFixed(2)
    }


    if (mae) {
        mae.innerText =
            metrics.mae.toFixed(2)
    }


    if (r2) {
        r2.innerText =
            metrics.r2.toFixed(3)
    }
}


document
    .getElementById(
        'btnRunPrediction'
    )
    .addEventListener(
        'click',
        runPredictionProcess
    )