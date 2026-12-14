
document.addEventListener("DOMContentLoaded", function () {

    const busCapacity = 60;

    let occupancyChart = null;
    let boardingChart = null;

    let latestPassengerCount = 0;
    let latestBoardingCount = 0;
    let latestAlightingCount = 0;


    // ---------------------------------------
    // UPDATE DASHBOARD CARDS
    // ---------------------------------------

    function updatePassengerCards(count, capacity = busCapacity) {

        latestPassengerCount = Number(count) || 0;

        document.getElementById("passengerCount").textContent =
            latestPassengerCount;

        const occupancy = Math.round(
            (latestPassengerCount / capacity) * 100
        );

        document.getElementById("occupancy").textContent =
            occupancy + "%";

        let status = "Normal Occupancy";

        if (latestPassengerCount > capacity) {
            status = "Overcrowding Detected";
        } else if (latestPassengerCount >= capacity * 0.9) {
            status = "Near Capacity";
        }

        document.getElementById("occupancyStatus").textContent = status;

        updateOccupancyChart(latestPassengerCount, capacity);
    }


    // ---------------------------------------
    // OCCUPANCY CHART
    // ---------------------------------------

    function updateOccupancyChart(count, capacity = busCapacity) {

        const canvas = document.getElementById("occupancyChart");

        if (!canvas || typeof Chart === "undefined") return;

        const available = Math.max(0, capacity - count);

        if (!occupancyChart) {

            occupancyChart = new Chart(canvas, {
                type: "doughnut",

                data: {
                    labels: ["Occupied", "Available"],

                    datasets: [{
                        data: [count, available],
                        backgroundColor: ["#38d9ff", "#263b57"],
                        borderWidth: 0
                    }]
                },

                options: {
                    responsive: true,

                    plugins: {
                        legend: {
                            labels: {
                                color: "#ffffff"
                            }
                        }
                    }
                }
            });

        } else {

            occupancyChart.data.datasets[0].data = [
                count,
                available
            ];

            occupancyChart.update();
        }
    }


    // ---------------------------------------
    // BOARDING AND ALIGHTING CHART
    // ---------------------------------------

    function updateBoardingChart(boarding, alighting) {

        const canvas = document.getElementById("boardingChart");

        if (!canvas || typeof Chart === "undefined") return;

        if (!boardingChart) {

            boardingChart = new Chart(canvas, {
                type: "bar",

                data: {
                    labels: ["Boarding", "Alighting"],

                    datasets: [{
                        label: "Passenger Count",

                        data: [boarding, alighting],

                        backgroundColor: ["#38d9ff", "#a78bfa"],
                        borderRadius: 8
                    }]
                },

                options: {
                    responsive: true,

                    plugins: {
                        legend: {
                            labels: {
                                color: "#ffffff"
                            }
                        }
                    },

                    scales: {
                        x: {
                            ticks: {
                                color: "#ffffff"
                            },
                            grid: {
                                display: false
                            }
                        },

                        y: {
                            beginAtZero: true,
                            ticks: {
                                color: "#ffffff"
                            },
                            grid: {
                                color: "#263b57"
                            }
                        }
                    }
                }
            });

        } else {

            boardingChart.data.datasets[0].data = [
                boarding,
                alighting
            ];

            boardingChart.update();
        }
    }


    // ---------------------------------------
    // AI PASSENGER COUNTING
    // ---------------------------------------

    async function loadPassengerCount() {

        const passengerCard =
            document.getElementById("passengerCount");

        passengerCard.textContent = "Scanning...";

        try {

            const response = await fetch("/scan-passengers", {
                method: "POST"
            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(data.message || "Passenger scan failed");
            }

            updatePassengerCards(
                data.passenger_count,
                data.capacity || busCapacity
            );

            console.log("Passenger Scan:", data);

        } catch (error) {

            console.error("Passenger API Error:", error);

            passengerCard.textContent = "Error";

            document.getElementById("occupancy").textContent = "--%";

            document.getElementById("occupancyStatus").textContent =
                "Unable to load passenger data";
        }
    }


    // ---------------------------------------
    // LIVE BOARDING AND ALIGHTING
    // ---------------------------------------

    async function loadBoardingStats() {

        try {

            const response = await fetch("/boarding-stats");

            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error("Unable to fetch boarding statistics");
            }

            latestBoardingCount = Number(data.entry) || 0;
            latestAlightingCount = Number(data.exit) || 0;

            document.getElementById("boardingCount").textContent =
                latestBoardingCount;

            document.getElementById("alightingCount").textContent =
                latestAlightingCount;

            updateBoardingChart(
                latestBoardingCount,
                latestAlightingCount
            );

            console.log("Boarding Stats:", data);

        } catch (error) {

            console.error("Boarding API Error:", error);

            document.getElementById("boardingCount").textContent = "--";
            document.getElementById("alightingCount").textContent = "--";
        }
    }


    // ---------------------------------------
    // EMERGENCY ALERT BUTTON
    // ---------------------------------------

    const emergencyButton = document.getElementById("emergencyBtn");

    if (emergencyButton) {

        emergencyButton.addEventListener("click", function () {

            document.getElementById("alertMessage").textContent =
                "Emergency Alert Triggered!";

            alert("GuardianX: Emergency Alert Triggered!");
        });
    }


    // ---------------------------------------
    // INITIAL DASHBOARD LOAD
    // ---------------------------------------

    loadPassengerCount();

    loadBoardingStats();

    // Refresh boarding and alighting values every second.
    setInterval(loadBoardingStats, 1000);

});
