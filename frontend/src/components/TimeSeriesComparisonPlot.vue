<template>
  <div id="scatterchart" class="chart-container">
    <Chart type="scatter" :data="chartData" :options="chartOptions" style="width: 100%; height: 500px;" />
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue';
import Chart from 'primevue/chart';
import { io } from 'socket.io-client';

// Reactive object to store time series data
// TODO investigate if this is required or chartdata is sufficient
const target_time_series = ref({});
const match_time_series = ref({});

// Reactive array to store chart data
const chartData = ref({
  labels: [], // Empty initially, set dynamically
  datasets: [
    {
      label: 'Target Audio',
      data: [],
      borderColor: '#42b883',  // Line color
      tension: 0.0, // No curve smoothing
      fill: false,
      pointBackgroundColor: '#42b883', // Scatter points color
      pointRadius: 3, // Scatter point size
    },
    {
      label: 'Match Amplitude Envelope', // Hardcoded ADSR curve
      data: [], // Fixed envelope data will be filled here
      borderColor: '#4277b8',  // Line color
      tension: 0.0, // No curve smoothing
      fill: false,
      pointBackgroundColor: '#4277b8', // Scatter points color
      pointRadius: 3, // Scatter point size
    },
  ],
});

// Chart options to disable animations and configure the X-axis
const chartOptions = ref({
  responsive: true,
  maintainAspectRatio: false,
  animation: false, // Disable animations
  plugins: {
    legend: {
      labels: {
        boxWidth: 20, // Set box width for square shape
        boxHeight: 10, // Explicitly set height for square boxes
        usePointStyle: false, // Ensure square boxes
      },
    },
  },
  scales: {
    x: {
      type: 'linear',
      position: 'bottom',
      title: {
        display: true,
        text: 'Time (seconds)',
      },
      ticks: {
        autoSkip: false,
        precision: 2,
        callback: (value) => value.toFixed(2),
      },
    },
    y: {
      title: {
        display: true,
        text: 'Amplitude',
      },
      // TODO - Make y-scaling dynamic based on max range target & match
      min: -100,
      max: 100,
    },
  },
});

// Helper function to update the chart data
function generateTimeSeriesData(matchedAudioData) {
  const { sample_rate, samples } = matchedAudioData;
  // Calculate the time increment between samples
  const timeIncrement = 1 / sample_rate;
  
  // Update the chart data
  chartData.value.datasets[chart_index].data = samples.map((amplitude, index) => ({
    x: index * timeIncrement,
    y: amplitude,
  }));
}

// Initialize WebSocket connection
const socket = io('http://127.0.0.1:5000');

// Function to update the match ADSR value based on incoming match JSON
socket.on('send_match', (data) => {
  if (data.matched_audio_data) {
    console.log('Updating ADSR plot with matched parameters');

    generateTimeSeriesData(data.matched_audio_data);
  }
  chartData.value = { ...chartData.value }; // Update chart data
});

// Lifecycle hook
onMounted(() => {
  console.log('Time series plotting component has been mounted');
});
</script>

<!-- Styling | TODO - move styling -->
<style scoped>
.chart-container {
  width: 100%;
  max-width: 800px;
  margin-top: 2rem;
  text-align: center;
}
</style>