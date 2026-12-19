<template>
    <div class="button-row">
      <div v-for="knob in localKnobs" :key="knob.id" class="knob-item">
        <!-- Knob component for controlling values -->
        <Knob v-model="knob.default_value" :min="knob.min" :max="knob.max" :step="knob.step"
          readonly />
        <span class="knob-label">{{ knob.display_name }}</span>
      </div>
    </div>
  </template>
  
  <script>
  import { reactive, watch } from 'vue';
  import Knob from 'primevue/knob';
  import { io } from 'socket.io-client';
  
  export default {
    name: 'MatchKnobs',
    components: {
      Knob,
    },
    props: {
      knobs: {
        type: Array,
        required: true,
      },
    },
    data() {
      return {
        localKnobs: reactive([...this.knobs]), // Create a local reactive copy
        socket: null, // Socket connection
      };
    },
    methods: {
      initSocket() {
        this.socket = io('http://127.0.0.1:5000');   
  
        this.socket.on('connect', () => console.log('Socket connected'));
        this.socket.on('disconnect', () => console.log('Socket disconnected'));
      },
      async sendParametersADSR() {
        
        const response = await axios.post("http://127.0.0.1:5000/send-parameters-adsr", {
          id: this.id, // Include the unique identifier
          value: this.knobValue,
        });
      }
    },
    mounted() {
      this.initSocket();
    },
    beforeUnmount() {
      if (this.socket) {
        this.socket.disconnect();
      }
    },
  };
  </script>
  
  <style>
  .knob-container {
    margin-bottom: 20px;
  }
  
  .knob-label {
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: bold;
  }
  
  .button-row {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    max-width: 100%;
    flex-wrap: wrap;
    justify-content: center;
  }
  
  .knob-item {
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  </style>
  