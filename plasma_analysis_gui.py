#!/usr/bin/env python3
"""
Plasma Analysis GUI with CNN-based Analysis (Fixed TensorFlow Version)
Uses TensorFlow for CNN inference and Grad-CAM
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk
from scipy.signal import filtfilt, firwin
from scipy.ndimage import gaussian_filter
import h5py

def create_convnet():
    """
    Create TensorFlow CNN equivalent to PyTorch ConvNet
    PyTorch input: (batch, 8, 128, 8) - 8 channels, 128 height, 8 width
    TensorFlow input: (batch, 128, 8, 8) - 128 height, 8 width, 8 channels
    """
    inputs = keras.Input(shape=(128, 8, 8))  # (height, width, channels)
    
    # Conv1: 8 -> 64 channels
    x = layers.Conv2D(64, kernel_size=3, strides=1, padding='same', 
                      activation='relu', name='conv1')(inputs)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # (64, 4, 64)
    
    # Conv2: 64 -> 32 channels
    x = layers.Conv2D(32, kernel_size=3, strides=1, padding='same',
                      activation='relu', name='conv2')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # (32, 2, 32)
    
    # Conv3: 32 -> 16 channels (Grad-CAM target layer)
    x = layers.Conv2D(16, kernel_size=3, strides=1, padding='same',
                      activation='relu', name='conv3')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # (16, 1, 16)
    
    # Conv4: 16 -> 128 channels with (16, 1) kernel
    x = layers.Conv2D(128, kernel_size=(16, 1), strides=1, padding='valid',
                      activation='relu', name='conv4')(x)  # (1, 1, 128)
    
    # Conv5: 128 -> 1 channel (output)
    x = layers.Conv2D(1, kernel_size=1, strides=1, padding='valid',
                      activation='sigmoid', name='conv5')(x)  # (1, 1, 1)
    
    model = keras.Model(inputs=inputs, outputs=x, name='ConvNet')
    return model


class GradCAM:
    """Grad-CAM implementation for TensorFlow"""
    
    def __init__(self, model, layer_name='conv3'):
        self.model = model
        self.layer_name = layer_name
        self.grad_model = self._create_grad_model()
    
    def _create_grad_model(self):
        """Create model that outputs both predictions and conv layer output"""
        conv_layer = self.model.get_layer(self.layer_name)
        return keras.Model(
            inputs=self.model.inputs,
            outputs=[self.model.output, conv_layer.output]
        )
    
    def compute_activation(self, input_data):
        """
        Compute Grad-CAM activation maps
        Returns radial and poloidal activation maps
        
        input_data: (1, 128, 8, 8) tensor
        conv3 output: (1, 16, 1, 16) tensor after maxpool
        """
        with tf.GradientTape() as tape:
            predictions, conv_output = self.grad_model(input_data, training=False)
            # Get the prediction value
            loss = predictions[0, 0, 0, 0]
        
        # Compute gradients with respect to conv_output
        grads = tape.gradient(loss, conv_output)
        
        # Global average pooling of gradients (over spatial dimensions)
        # conv_output shape: (1, 16, 1, 16) -> pool over (1, 2) to get (1, 16)
        pooled_grads = tf.reduce_mean(grads, axis=[1, 2])  # (1, 16)
        
        # Get single sample - convert to numpy to allow item assignment
        conv_output_np = conv_output[0].numpy()  # (16, 1, 16)
        pooled_grads_np = pooled_grads[0].numpy()  # (16,)
        
        # Weight each channel by the pooled gradient
        for i in range(conv_output_np.shape[-1]):
            conv_output_np[:, :, i] *= pooled_grads_np[i]
        
        # Convert back to tensor for consistency
        conv_output_weighted = tf.constant(conv_output_np)
        
        # For radial direction: mean over axis 1 (width dimension)
        # conv_output_weighted: (16, 1, 16) -> mean over axis 1 -> (16, 16)
        activation_radial = tf.reduce_mean(conv_output_weighted, axis=1)  # (16, 16)
        activation_radial = tf.nn.relu(activation_radial)
        
        # For poloidal direction: mean over axis 0 (height dimension) 
        # conv_output_weighted: (16, 1, 16) -> mean over axis 0 -> (1, 16)
        activation_poloidal = tf.reduce_mean(conv_output_weighted, axis=0)  # (1, 16)
        activation_poloidal = tf.nn.relu(activation_poloidal)
        activation_poloidal = tf.squeeze(activation_poloidal[0:1,:], axis=0)  # (16,)
        
        # Convert to numpy and transpose to get proper shape
        act_rad = activation_radial.numpy().T  # (16, 16) -> match expected (16, 8) after adjustment
        act_pol = activation_poloidal.numpy()  # (16,)
        
        # Normalize
        if np.max(act_rad) > 0:
            act_rad = act_rad / np.max(act_rad)
        if np.max(act_pol) > 0:
            act_pol = act_pol / np.max(act_pol)
        
        # Adjust dimensions to match expected output (16, 8)
        # Take mean or slice to get 8 channels
        if act_rad.shape[1] != 8:
            # Reshape by averaging pairs of channels
            act_rad_new = np.zeros((act_rad.shape[0], 8))
            for i in range(8):
                act_rad_new[:, i] = np.mean(act_rad[:, i*2:(i+1)*2], axis=1)
            act_rad = act_rad_new
        
        # For poloidal, expand to (16, 8)
        act_pol = np.tile(act_pol[:, np.newaxis], (1, 8))
        
        return act_rad, act_pol


class PlasmaAnalysisGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Plasma Analysis GUI - CNN-based Analysis (TensorFlow)")
        
        # Selection states
        self.time1_idx = None
        self.time2_idx = None
        self.radial_location = None
        self.selection_mode = 'time1'
        
        # Store colorbar references
        self.colorbars = {}
        
        # Initialize CNN model
        print("Creating CNN model...")
        self.model = create_convnet()
        self.model.summary()
        print("\nModel created successfully!")
        
        self.grad_cam = GradCAM(self.model, layer_name='conv3')
        
        # Generate realistic BES data
        self.generate_bes_data()
        
        # Process data through CNN
        self.process_with_cnn()
        
        # Create UI
        self.create_control_panel()
        self.create_figure_panels()
        
        # Initial plot
        self.update_all_panels()
        
    def generate_bes_data(self):
        """Generate realistic BES data: 64 channels (8x8), 1 MHz sampling"""
        print("\nGenerating realistic BES data...")
        
        # Time parameters (1 MHz sampling = 1 microsecond resolution)
        self.time_ms = np.linspace(4580, 4700, 120000)  # 120 ms of data
        self.dt_us = 1.0  # 1 microsecond sampling
        self.fs = 1e6  # 1 MHz sampling rate
        
        # BES array: 8 radial × 8 poloidal = 64 channels
        self.n_radial_ch = 8
        self.n_poloidal_ch = 8
        self.n_channels = 64
        
        # Generate signals for each channel
        np.random.seed(42)
        self.signals = np.zeros((self.n_channels, len(self.time_ms)))
        
        # Create realistic plasma fluctuations
        for ch in range(self.n_channels):
            # Base turbulence (multiple frequencies)
            for freq in [10e3, 25e3, 50e3, 100e3]:  # kHz range
                phase = np.random.rand() * 2 * np.pi
                self.signals[ch, :] += np.sin(2 * np.pi * freq * self.time_ms / 1000 + phase)
            
            # Add ELM events (periodic bursts)
            elm_times_ms = [4600, 4620, 4640, 4660, 4680]
            for elm_time in elm_times_ms:
                elm_idx = np.argmin(np.abs(self.time_ms - elm_time))
                elm_width = 200  # microseconds
                elm_envelope = np.exp(-((np.arange(len(self.time_ms)) - elm_idx)**2) / (2 * elm_width**2))
                
                # Different channels see ELM with different amplitudes
                radial_idx = ch // 8
                poloidal_idx = ch % 8
                amplitude = 3.0 * (1 + 0.2 * radial_idx) * (1 + 0.1 * poloidal_idx)
                self.signals[ch, :] += amplitude * elm_envelope
            
            # Add realistic noise
            self.signals[ch, :] += 0.3 * np.random.randn(len(self.time_ms))


        with h5py.File('/fusion/projects/diagnostics/bes/joungs/ELMlabels/bes_signals_184468.hdf5','r') as f:
            self.time_ms = f['184468']['bes_time'][:]
            telmmask = np.where((self.time_ms > 4580) & (self.time_ms <= 4700))[0]
            self.signals = f['184468']['bes_signals'][:][:, telmmask]
            self.time_ms = self.time_ms[telmmask]
        
        # Mimic original code: multiply last 32 channels by 2
        self.signals[32:, :] *= 2
        
        # Create band-pass filter (15-150 kHz)
        numtaps = 501
        self.filter_b = firwin(numtaps, [15e3, 150e3], pass_zero=False, fs=self.fs)
        
        print(f"  BES data shape: {self.signals.shape}")
        print(f"  Time range: {self.time_ms[0]:.1f} - {self.time_ms[-1]:.1f} ms")
        print(f"  Channels: {self.n_channels} (8x8 array)")
        print(f"  Sampling rate: {self.fs/1e6:.1f} MHz")
        
    def process_with_cnn(self):
        """Process BES data through CNN to get predictions and activations"""
        print("\nProcessing data through CNN...")
        
        # Apply band-pass filter
        print("  Applying band-pass filter...")
        filtered_signals = np.zeros_like(self.signals)
        for ch in range(self.n_channels):
            filtered_signals[ch, :] = filtfilt(self.filter_b, 1, self.signals[ch, :])
        
        # Normalize (per time point, matching original code)
        print("  Normalizing signals...")
        std_per_time = np.std(filtered_signals, axis=0, keepdims=True)
        std_per_time[std_per_time == 0] = 1.0
        self.norm_signals = filtered_signals / std_per_time
        
        # Prepare input windows for CNN (128 time steps, stride 128)
        ndist_t = 128
        # Start from index 127 (to have 128 samples looking back)
        self.time_indices = np.arange(127, len(self.time_ms) - 1, 128)
        n_windows = len(self.time_indices)
        
        print(f"  Creating {n_windows} input windows...")
        print(f"  Each window: 128 time steps × 8×8 spatial channels")
        
        # Preallocate arrays
        self.pelm = np.zeros(n_windows)
        self.act_radial = np.zeros((n_windows, 16, 8))
        self.act_poloidal = np.zeros((n_windows, 16, 8))
        self.filtered_ch_data = np.zeros((n_windows, 128, 8, 8))
        
        # Process in batches
        batch_size = 32
        print(f"  Running CNN inference (batch_size={batch_size})...")
        
        for batch_start in range(0, n_windows, batch_size):
            batch_end = min(batch_start + batch_size, n_windows)
            batch_indices = self.time_indices[batch_start:batch_end]
            
            # Prepare batch
            batch_data = []
            for idx in batch_indices:
                # Get 128 time steps ending at idx (matching PyTorch code)
                # norm_signals: (64, time) -> slice time, then reshape to (128, 8, 8)
                window = self.norm_signals[:, idx-127:idx+1].T  # (128, 64)
                
                # Reshape to 8x8 spatial array: (128, 8, 8)
                # Match the transpose in PyTorch code: .transpose(0, 2, 1, 3)
                window_2d = window.reshape(128, 8, 8)
                batch_data.append(window_2d)
                
                # Store for visualization
                self.filtered_ch_data[len(batch_data) - 1 + batch_start] = window_2d
            
            # Convert to numpy array and ensure correct shape
            batch_data = np.array(batch_data)  # (batch, 128, 8, 8)
            
            # CNN inference
            try:
                predictions = self.model.predict(batch_data, verbose=0)
                self.pelm[batch_start:batch_end] = predictions[:, 0, 0, 0]
            except Exception as e:
                print(f"  Error in CNN prediction: {e}")
                print(f"  Batch data shape: {batch_data.shape}")
                raise
            
            # Compute Grad-CAM activations for each sample
            for i in range(len(batch_data)):
                try:
                    sample = batch_data[i:i+1]  # Keep batch dimension
                    act_rad, act_pol = self.grad_cam.compute_activation(sample)
                    
                    self.act_radial[batch_start + i] = act_rad
                    self.act_poloidal[batch_start + i] = act_pol
                except Exception as e:
                    print(f"  Error in Grad-CAM at index {batch_start + i}: {e}")
                    # Fill with zeros if there's an error
                    self.act_radial[batch_start + i] = np.zeros((16, 8))
                    self.act_poloidal[batch_start + i] = np.zeros((16, 8))
            
            if (batch_start // batch_size) % 10 == 0:
                print(f"  Processed {batch_end}/{n_windows} windows...")
        
        # Smooth pELM predictions
        N = 8
        self.pelm_smooth = np.convolve(self.pelm, np.ones(N)/N, mode='valid')
        
        # Create gamma contour data (simplified)
        self.create_gamma_data()
        
        print("  CNN processing complete!\n")
        
    def create_gamma_data(self):
        """Create gamma contour data from signals"""
        # Simplified: use signal magnitude as proxy for gamma intensity
        n_radial_fine = 32
        self.radius_axis = np.linspace(2.22, 2.26, n_radial_fine)
        
        # Downsample signals for gamma representation
        downsample_factor = 100
        n_time_ds = len(self.time_ms) // downsample_factor
        self.time_ms_ds = self.time_ms[::downsample_factor]
        
        # Create gamma contour from averaged signal magnitude
        self.gamma_contour = np.zeros((n_radial_fine, n_time_ds))
        for i in range(n_radial_fine):
            # Use interpolation of radial channels
            ch_idx = int(i * 8 / n_radial_fine)
            if ch_idx >= 8:
                ch_idx = 7
            
            # Average over poloidal direction
            signal_avg = np.mean(self.signals[ch_idx*8:(ch_idx+1)*8, ::downsample_factor], axis=0)
            self.gamma_contour[i, :] = np.abs(signal_avg)
        
        # Smooth
        self.gamma_contour = gaussian_filter(self.gamma_contour, sigma=[1, 2])
        
        # Compute radial saliency (simplified)
        self.radial_saliency = np.zeros((len(self.time_indices), 8))
        for i, t_idx in enumerate(self.time_indices):
            for r in range(8):
                # Average magnitude across poloidal direction
                self.radial_saliency[i, r] = np.mean(np.abs(
                    self.norm_signals[r*8:(r+1)*8, t_idx]
                ))
        self.radial_saliency = np.clip(self.radial_saliency, 0, 2)
        
    def create_control_panel(self):
        """Create control panel with buttons and information"""
        control_frame = ttk.Frame(self.root)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        title_label = ttk.Label(control_frame, text="Plasma Analysis GUI - CNN Analysis (TensorFlow)", 
                               font=('Arial', 14, 'bold'))
        title_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(control_frame, text="Selection Mode:").pack(side=tk.LEFT, padx=5)
        
        self.mode_var = tk.StringVar(value='time1')
        ttk.Radiobutton(control_frame, text="Time 1 (Orange)", variable=self.mode_var,
                       value='time1', command=self.change_selection_mode).pack(side=tk.LEFT)
        ttk.Radiobutton(control_frame, text="Time 2 (Green)", variable=self.mode_var,
                       value='time2', command=self.change_selection_mode).pack(side=tk.LEFT)
        ttk.Radiobutton(control_frame, text="Radial Location (Red)", variable=self.mode_var,
                       value='radial', command=self.change_selection_mode).pack(side=tk.LEFT)
        
        ttk.Button(control_frame, text="Reset Time Selections", 
                  command=self.reset_time_selections).pack(side=tk.LEFT, padx=10)
        ttk.Button(control_frame, text="Reset Radial Selection", 
                  command=self.reset_radial_selection).pack(side=tk.LEFT)
        
        self.info_label = ttk.Label(control_frame, text="Click on Fig.(1) or Fig.(4) to make selections")
        self.info_label.pack(side=tk.LEFT, padx=20)
        
    def create_figure_panels(self):
        """Create all 19 figure panels with correct layout"""
        main_frame = ttk.Frame(self.root)
        main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        canvas_widget = tk.Canvas(main_frame, bg='white')
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=canvas_widget.yview)
        scrollable_frame = ttk.Frame(canvas_widget)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas_widget.configure(scrollregion=canvas_widget.bbox("all"))
        )
        
        canvas_widget.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas_widget.configure(yscrollcommand=scrollbar.set)
        
        canvas_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Create figure with 3 columns: [1-5], [6-12], [13-19]
        # self.fig = Figure(figsize=(22, 32), dpi=80)
        # self.fig = Figure(figsize=(32, 22), dpi=50)
        self.fig = Figure(figsize=(24, 10), dpi=70)
        
        import matplotlib.gridspec as gridspec
        gs = gridspec.GridSpec(5, 5, figure=self.fig, hspace=0.55, wspace=0.25,
                              width_ratios=[1, 1, 1, 1, 1])
        
        # # Column 1: Fig 1-5
        # self.ax1 = self.fig.add_subplot(gs[0, 0])   # Fig 1
        # self.ax2 = self.fig.add_subplot(gs[1, 0])   # Fig 2
        # self.ax3 = self.fig.add_subplot(gs[2, 0])   # Fig 3
        # self.ax4 = self.fig.add_subplot(gs[4, 0]) # Fig 4 (taller)
        # self.ax5 = self.fig.add_subplot(gs[5, 0]) # Fig 5 (taller)
        
        # # Column 2: Fig 6-12
        # self.ax6 = self.fig.add_subplot(gs[0, 1])   # Fig 6
        # self.ax7 = self.fig.add_subplot(gs[1, 1])   # Fig 7
        # self.ax8 = self.fig.add_subplot(gs[2, 1])   # Fig 8
        # self.ax9 = self.fig.add_subplot(gs[3, 1])   # Fig 9
        # self.ax10 = self.fig.add_subplot(gs[4, 1])  # Fig 10
        # self.ax11 = self.fig.add_subplot(gs[5, 1])  # Fig 11
        # self.ax12 = self.fig.add_subplot(gs[6, 1])  # Fig 12
        
        # # Column 3: Fig 13-19
        # self.ax13 = self.fig.add_subplot(gs[0, 2])  # Fig 13
        # self.ax14 = self.fig.add_subplot(gs[1, 2])  # Fig 14
        # self.ax15 = self.fig.add_subplot(gs[2, 2])  # Fig 15
        # self.ax16 = self.fig.add_subplot(gs[3, 2])  # Fig 16
        # self.ax17 = self.fig.add_subplot(gs[4, 2])  # Fig 17
        # self.ax18 = self.fig.add_subplot(gs[5, 2])  # Fig 18
        # self.ax19 = self.fig.add_subplot(gs[6, 2])  # Fig 19
        # Column 1: Fig 1-5
        self.ax1 = self.fig.add_subplot(gs[0, 0])   # Fig 1
        self.ax2 = self.fig.add_subplot(gs[1, 0])   # Fig 2
        self.ax3 = self.fig.add_subplot(gs[2, 0])   # Fig 3
        self.ax4 = self.fig.add_subplot(gs[3, 0]) # Fig 4 (taller)
        self.ax5 = self.fig.add_subplot(gs[4, 0]) # Fig 5 (taller)
        
        # Column 2: Fig 6-12
        self.ax6 = self.fig.add_subplot(gs[0, 1])   # Fig 6
        self.ax7 = self.fig.add_subplot(gs[1, 1])   # Fig 7
        self.ax8 = self.fig.add_subplot(gs[2, 1])   # Fig 8
        self.ax9 = self.fig.add_subplot(gs[0, 2])   # Fig 9
        self.ax10 = self.fig.add_subplot(gs[1, 2])  # Fig 10
        self.ax11 = self.fig.add_subplot(gs[2, 2])  # Fig 11
        self.ax12 = self.fig.add_subplot(gs[3:5, 1])  # Fig 12
        
        # Column 3: Fig 13-19
        self.ax13 = self.fig.add_subplot(gs[0, 3])  # Fig 13
        self.ax14 = self.fig.add_subplot(gs[1, 3])  # Fig 14
        self.ax15 = self.fig.add_subplot(gs[2, 3])  # Fig 15
        self.ax16 = self.fig.add_subplot(gs[0, 4])  # Fig 16
        self.ax17 = self.fig.add_subplot(gs[1, 4])  # Fig 17
        self.ax18 = self.fig.add_subplot(gs[2, 4])  # Fig 18
        self.ax19 = self.fig.add_subplot(gs[3:5, 3])  # Fig 19

        
        self.canvas = FigureCanvasTkAgg(self.fig, master=scrollable_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        
    def change_selection_mode(self):
        self.selection_mode = self.mode_var.get()
        self.update_info_label()
        
    def update_info_label(self):
        if self.selection_mode == 'time1':
            msg = "Click on Fig.(1) to select Time 1 (orange line)"
        elif self.selection_mode == 'time2':
            msg = "Click on Fig.(1) to select Time 2 (green line)"
        else:
            msg = "Click on Fig.(4) to select Radial Location (red line)"
        
        selections = []
        if self.time1_idx is not None:
            t_ms = self.time_ms_ds[self.time1_idx]
            selections.append(f"Time1={t_ms:.1f}ms")
        if self.time2_idx is not None:
            t_ms = self.time_ms_ds[self.time2_idx]
            selections.append(f"Time2={t_ms:.1f}ms")
        if self.radial_location is not None:
            selections.append(f"Radial={self.radial_location:.4f}m")
        
        if selections:
            msg += " | " + ", ".join(selections)
        
        self.info_label.config(text=msg)
    
    def time_ds_to_window_idx(self, time_ds_idx):
        """Convert time_ms_ds index to CNN window index (time_indices)"""
        # Get the actual time value
        time_val = self.time_ms_ds[time_ds_idx]
        # Find nearest time_indices value
        time_for_windows = self.time_ms[self.time_indices]
        window_idx = np.argmin(np.abs(time_for_windows - time_val))
        return window_idx
    
    def add_colorbar(self, ax, im, ax_key):
        if ax_key in self.colorbars and self.colorbars[ax_key] is not None:
            try:
                self.colorbars[ax_key].remove()
            except:
                pass
        self.colorbars[ax_key] = plt.colorbar(im, ax=ax)
        return self.colorbars[ax_key]
    
    def on_click(self, event):
        if event.inaxes is None:
            return
        
        if event.inaxes == self.ax1 and self.selection_mode in ['time1', 'time2']:
            clicked_time = event.xdata
            time_idx = np.argmin(np.abs(self.time_ms_ds - clicked_time))
            
            if self.selection_mode == 'time1':
                self.time1_idx = time_idx
                print(f"Time 1 selected: {self.time_ms_ds[time_idx]:.2f} ms")
            else:
                self.time2_idx = time_idx
                print(f"Time 2 selected: {self.time_ms_ds[time_idx]:.2f} ms")
            
            self.update_all_panels()
            
        elif event.inaxes == self.ax4 and self.selection_mode == 'radial':
            self.radial_location = event.ydata
            print(f"Radial location selected: {self.radial_location:.4f} m")
            self.update_all_panels()
        
        self.update_info_label()
        
    def reset_time_selections(self):
        self.time1_idx = None
        self.time2_idx = None
        self.update_all_panels()
        self.update_info_label()
        
    def reset_radial_selection(self):
        self.radial_location = None
        self.update_all_panels()
        self.update_info_label()
        
    def update_all_panels(self):
        """Update all panels"""
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4, self.ax5,
                   self.ax6, self.ax7, self.ax8, self.ax9, self.ax10, 
                   self.ax11, self.ax12, self.ax13, self.ax14, self.ax15,
                   self.ax16, self.ax17, self.ax18, self.ax19]:
            ax.clear()
        
        self.plot_fig1()
        self.plot_fig2()
        self.plot_fig3()
        self.plot_fig4()
        self.plot_fig5()
        
        if self.time1_idx is not None:
            self.plot_fig6()
            self.plot_fig7()
            self.plot_fig8()
            self.plot_fig13()
            self.plot_fig14()
            self.plot_fig15()
        else:
            for ax in [self.ax6, self.ax7, self.ax8, self.ax13, self.ax14, self.ax15]:
                ax.text(0.5, 0.5, 'Select Time 1', ha='center', va='center',
                       transform=ax.transAxes, fontsize=11, color='gray')
                ax.set_xticks([])
                ax.set_yticks([])
        
        if self.time2_idx is not None:
            self.plot_fig9()
            self.plot_fig10()
            self.plot_fig11()
            self.plot_fig16()
            self.plot_fig17()
            self.plot_fig18()
        else:
            for ax in [self.ax9, self.ax10, self.ax11, self.ax16, self.ax17, self.ax18]:
                ax.text(0.5, 0.5, 'Select Time 2', ha='center', va='center',
                       transform=ax.transAxes, fontsize=11, color='gray')
                ax.set_xticks([])
                ax.set_yticks([])
        
        if self.time1_idx is not None and self.time2_idx is not None:
            self.plot_fig12()
            self.plot_fig19()
        else:
            for ax in [self.ax12, self.ax19]:
                ax.text(0.5, 0.5, 'Select both times', ha='center', va='center',
                       transform=ax.transAxes, fontsize=11, color='gray')
                ax.set_xticks([])
                ax.set_yticks([])
        
        self.canvas.draw()
    
    def plot_fig1(self):
        """Fig 1: Data signal in time"""
        # Plot one channel
        self.ax1.plot(self.time_ms_ds, self.signals[0, ::100], 'b-', linewidth=0.6)
        
        if self.time1_idx is not None:
            self.ax1.axvline(self.time_ms_ds[self.time1_idx], color='orange', 
                           linewidth=2, linestyle='--', label='time₁')
        if self.time2_idx is not None:
            self.ax1.axvline(self.time_ms_ds[self.time2_idx], color='green', 
                           linewidth=2, linestyle='--', label='time₂')
        
        # self.ax1.set_xlabel('Time [ms]', fontsize=9)
        self.ax1.set_ylabel('Signal', fontsize=9)
        self.ax1.set_title('Fig. (1): Data signal in time\n(Click to select time)', fontsize=10)
        if self.time1_idx is not None or self.time2_idx is not None:
            self.ax1.legend(fontsize=8)
        self.ax1.grid(True, alpha=0.3)
        self.ax1.tick_params(labelsize=8)
    
    def plot_fig2(self):
        """Fig 2: α^R in time"""
        # Create time axis that matches time_indices (used for radial_saliency)
        time_for_saliency = self.time_ms[self.time_indices]
        
        # Downsample both time and data by the same factor
        downsample_factor = 10
        time_plot = time_for_saliency[::downsample_factor]
        saliency_plot = self.radial_saliency[::downsample_factor].T
        
        im = self.ax2.contourf(time_plot, np.arange(8),
                               saliency_plot, levels=15, cmap='viridis')
        # self.ax2.set_xlabel('Time [ms]', fontsize=9)
        self.ax2.set_ylabel('Radial ch', fontsize=9)
        self.ax2.set_title('Fig. (2): α^R in time', fontsize=10)
        # self.add_colorbar(self.ax2, im, 'ax2')
        self.ax2.tick_params(labelsize=8)
    
    def plot_fig3(self):
        """Fig 3: pELM in time"""
        # pelm is computed at time_indices
        time_for_pelm = self.time_ms[self.time_indices]
        self.ax3.plot(time_for_pelm, self.pelm, 'b-', linewidth=1.2)
        # self.ax3.set_xlabel('Time [ms]', fontsize=9)
        self.ax3.set_ylabel('pELM', fontsize=9)
        self.ax3.set_title('Fig. (3): pELM in time', fontsize=10)
        self.ax3.set_ylim([0, 1])
        self.ax3.grid(True, alpha=0.3)
        self.ax3.tick_params(labelsize=8)
    
    def plot_fig4(self):
        """Fig 4: Gamma contour"""
        im = self.ax4.contourf(self.time_ms_ds, self.radius_axis,
                               self.gamma_contour, levels=20, cmap='jet')
        
        if self.radial_location is not None:
            self.ax4.axhline(self.radial_location, color='red', 
                           linewidth=2, linestyle='--')
        
        # self.ax4.set_xlabel('Time [ms]', fontsize=9)
        self.ax4.set_ylabel('Radius [m]', fontsize=9)
        self.ax4.set_title('Fig. (4): Gamma contour in time (Click to select radial location)', fontsize=10)
        # self.add_colorbar(self.ax4, im, 'ax4')
        self.ax4.tick_params(labelsize=8)
    
    def plot_fig5(self):
        """Fig 5: Gamma at selected location"""
        if self.radial_location is not None:
            r_idx = np.argmin(np.abs(self.radius_axis - self.radial_location))
            self.ax5.plot(self.time_ms_ds, self.gamma_contour[r_idx, :], 'b-', linewidth=1.2)
            self.ax5.set_title(f'Fig. (5): Gamma at r={self.radial_location:.4f}m', fontsize=10)
        else:
            self.ax5.set_title('Fig. (5): Gamma at location (Select in Fig. 4)', fontsize=10)
        
        self.ax5.set_xlabel('Time [ms]', fontsize=9)
        self.ax5.set_ylabel('Gamma', fontsize=9)
        self.ax5.grid(True, alpha=0.3)
        self.ax5.tick_params(labelsize=8)
    
    def plot_fig6(self):
        """Fig 6: Filtered ch^R at time1"""
        window_idx = self.time_ds_to_window_idx(self.time1_idx)
        data = self.filtered_ch_data[window_idx, :, :, 3]  # One radial slice
        time_us = np.linspace(-128, 0, 128)
        # im = self.ax6.contourf(np.arange(8), time_us, data, levels=15, cmap='bwr')
        # im = self.ax6.contourf(time_us, np.arange(8), np.transpose(data, (1,0,2)), levels=15, cmap='bwr')
        im = self.ax6.contourf(time_us, np.arange(8), data.T, levels=15, cmap='bwr')
        self.ax6.set_ylabel('Radial ch', fontsize=9)
        # self.ax6.set_xlabel('Time [μs]', fontsize=9)
        self.ax6.set_title(r'Fig. (6): $ch^R$ at time₁', fontsize=10)
        self.add_colorbar(self.ax6, im, 'ax6')
        self.ax6.tick_params(labelsize=8)
    
    def plot_fig7(self):
        """Fig 7: S_R at time1"""
        window_idx = self.time_ds_to_window_idx(self.time1_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_radial), window_idx + 16)
        data = self.act_radial[start:end].mean(axis=2)
        time_us = np.linspace(-128, 0, 4)
        im = self.ax7.contourf(time_us, np.arange(16), data.T, levels=15, cmap='viridis')
        # im = self.ax7.contourf(np.arange(16), np.arange(len(data)), data, levels=15, cmap='viridis')
        self.ax7.set_ylabel(r'$S_R$', fontsize=9)
        self.ax7.set_xlabel('Time [μs]', fontsize=9)
        self.ax7.set_title(r'Fig. (7): $S_R$ at time₁', fontsize=10)
        self.add_colorbar(self.ax7, im, 'ax7')
        self.ax7.tick_params(labelsize=8)
    
    def plot_fig8(self):
        """Fig 8: Statistics at time1"""
        window_idx = self.time_ds_to_window_idx(self.time1_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_radial), window_idx + 16)
        data = self.act_radial[start:end].mean(axis=2)
        mean_val = data.mean(axis=1)
        std_val = data.std(axis=1)
        y_axis = np.arange(len(data))
        time_us = np.linspace(-128, 0, 4)
        self.ax8.plot(time_us, mean_val, 'rs-', label='μ^R', markersize=4)
        self.ax8.plot(time_us, std_val, 'r--', label='σ^R', linewidth=1.5)
        self.ax8.set_ylabel('Value', fontsize=9)
        self.ax8.set_xlabel('Time [μs]', fontsize=9)
        self.ax8.set_title(r'Fig. (8): $μ^R$, $σ^R$', fontsize=10)
        self.ax8.legend(fontsize=8)
        self.ax8.grid(True, alpha=0.3)
        self.ax8.tick_params(labelsize=8)
    
    def plot_fig9(self):
        """Fig 9: Filtered ch^R at time2"""
        window_idx = self.time_ds_to_window_idx(self.time2_idx)
        data = self.filtered_ch_data[window_idx, :, :, 3]
        time_us = np.linspace(-128, 0, 128)
        # im = self.ax9.contourf(np.arange(8), time_us, data, levels=15, cmap='bwr')
        # im = self.ax9.contourf(time_us, np.arange(8), np.transpose(data, (1, 0, 2)), levels=15, cmap='bwr')
        im = self.ax9.contourf(time_us, np.arange(8), data.T, levels=15, cmap='bwr')
        self.ax9.set_ylabel('Poloidal ch', fontsize=9)
        self.ax9.set_xlabel('Time [μs]', fontsize=9)
        self.ax9.set_title(r'Fig. (9): $ch^R$ at time₂', fontsize=10)
        self.add_colorbar(self.ax9, im, 'ax9')
        self.ax9.tick_params(labelsize=8)
    
    def plot_fig10(self):
        """Fig 10: S_R at time2"""
        window_idx = self.time_ds_to_window_idx(self.time2_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_radial), window_idx + 16)
        data = self.act_radial[start:end].mean(axis=2)
        # im = self.ax10.contourf(np.arange(16), np.arange(len(data)), data, levels=15, cmap='viridis')
        time_us = np.linspace(-128, 0, 128)
        im = self.ax10.contourf(np.arange(len(data)), np.arange(16), data.T, levels=15, cmap='viridis')
        self.ax10.set_ylabel('Time offset', fontsize=9)
        self.ax10.set_xlabel('S_R', fontsize=9)
        self.ax10.set_title('Fig. (10): S_R at time₂', fontsize=10)
        self.add_colorbar(self.ax10, im, 'ax10')
        self.ax10.tick_params(labelsize=8)
    
    def plot_fig11(self):
        """Fig 11: Statistics at time2"""
        window_idx = self.time_ds_to_window_idx(self.time2_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_radial), window_idx + 16)
        data = self.act_radial[start:end].mean(axis=2)
        mean_val = data.mean(axis=1)
        std_val = data.std(axis=1)
        y_axis = np.arange(len(data))
        self.ax11.plot(y_axis, mean_val, 'bs-', label='μ^R', markersize=4)
        self.ax11.plot(y_axis, std_val, 'b--', label='σ^R', linewidth=1.5)
        self.ax11.set_ylabel('Value', fontsize=9)
        self.ax11.set_xlabel('Position', fontsize=9)
        self.ax11.set_title('Fig. (11): μ^R, σ^R', fontsize=10)
        self.ax11.legend(fontsize=8)
        self.ax11.grid(True, alpha=0.3)
        self.ax11.tick_params(labelsize=8)
    
    def plot_fig12(self):
        """Fig 12: Correlation radial"""
        window_idx1 = self.time_ds_to_window_idx(self.time1_idx)
        start1 = max(0, window_idx1 - 16)
        end1 = min(len(self.act_radial), window_idx1 + 16)
        data1 = self.act_radial[start1:end1].mean(axis=2)
        mean1 = data1.mean(axis=1)
        std1 = data1.std(axis=1)
        
        window_idx2 = self.time_ds_to_window_idx(self.time2_idx)
        start2 = max(0, window_idx2 - 16)
        end2 = min(len(self.act_radial), window_idx2 + 16)
        data2 = self.act_radial[start2:end2].mean(axis=2)
        mean2 = data2.mean(axis=1)
        std2 = data2.std(axis=1)
        
        self.ax12.plot(std1, mean1, 'r+', alpha=0.7, markersize=7, mew=2, label='time₁')
        self.ax12.plot(std2, mean2, 'bx', alpha=0.7, markersize=7, mew=2, label='time₂')
        self.ax12.plot([0, 1], [0, 1], 'k:', alpha=0.5)
        self.ax12.set_xlabel('σ^R', fontsize=9)
        self.ax12.set_ylabel('μ^R', fontsize=9)
        self.ax12.set_title('Fig. (12): μ^R vs σ^R', fontsize=10)
        self.ax12.legend(fontsize=8)
        self.ax12.grid(True, alpha=0.3)
        self.ax12.set_xlim([0, 1])
        self.ax12.set_ylim([0, 1])
        self.ax12.tick_params(labelsize=8)
    
    def plot_fig13(self):
        """Fig 13: Filtered ch^θ at time1"""
        window_idx = self.time_ds_to_window_idx(self.time1_idx)
        data = self.filtered_ch_data[window_idx, :, 3, :]  # One poloidal slice
        time_us = np.linspace(-128, 0, 128)
        im = self.ax13.contourf(time_us, np.arange(8), data.T, levels=15, cmap='bwr')
        self.ax13.set_ylabel('Radial ch', fontsize=9)
        self.ax13.set_xlabel('Time [μs]', fontsize=9)
        self.ax13.set_title('Fig. (13): ch^θ at time₁', fontsize=10)
        self.add_colorbar(self.ax13, im, 'ax13')
        self.ax13.tick_params(labelsize=8)
    
    def plot_fig14(self):
        """Fig 14: S_θ at time1"""
        window_idx = self.time_ds_to_window_idx(self.time1_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_poloidal), window_idx + 16)
        data = self.act_poloidal[start:end].mean(axis=2)
        # im = self.ax14.contourf(np.arange(16), np.arange(len(data)), data, levels=15, cmap='viridis')
        im = self.ax14.contourf(np.arange(len(data)), np.arange(16), data.T, levels=15, cmap='viridis')
        self.ax14.set_ylabel('Time offset', fontsize=9)
        self.ax14.set_xlabel('S_θ', fontsize=9)
        self.ax14.set_title('Fig. (14): S_θ at time₁', fontsize=10)
        self.add_colorbar(self.ax14, im, 'ax14')
        self.ax14.tick_params(labelsize=8)
    
    def plot_fig15(self):
        """Fig 15: Statistics at time1"""
        window_idx = self.time_ds_to_window_idx(self.time1_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_poloidal), window_idx + 16)
        data = self.act_poloidal[start:end].mean(axis=2)
        mean_val = data.mean(axis=1)
        std_val = data.std(axis=1)
        y_axis = np.arange(len(data))
        self.ax15.plot(y_axis, mean_val, 'rs-', label='μ^θ', markersize=4)
        self.ax15.plot(y_axis, std_val, 'r--', label='σ^θ', linewidth=1.5)
        self.ax15.set_ylabel('Value', fontsize=9)
        self.ax15.set_xlabel('Position', fontsize=9)
        self.ax15.set_title('Fig. (15): μ^θ, σ^θ', fontsize=10)
        self.ax15.legend(fontsize=8)
        self.ax15.grid(True, alpha=0.3)
        self.ax15.tick_params(labelsize=8)
    
    def plot_fig16(self):
        """Fig 16: Filtered ch^θ at time2"""
        window_idx = self.time_ds_to_window_idx(self.time2_idx)
        data = self.filtered_ch_data[window_idx, :, 3, :]
        time_us = np.linspace(-128, 0, 128)
        im = self.ax16.contourf(time_us, np.arange(8), data.T, levels=15, cmap='bwr')
        self.ax16.set_ylabel('Radial ch', fontsize=9)
        self.ax16.set_xlabel('Time [μs]', fontsize=9)
        self.ax16.set_title('Fig. (16): ch^θ at time₂', fontsize=10)
        self.add_colorbar(self.ax16, im, 'ax16')
        self.ax16.tick_params(labelsize=8)
    
    def plot_fig17(self):
        """Fig 17: S_θ at time2"""
        window_idx = self.time_ds_to_window_idx(self.time2_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_poloidal), window_idx + 16)
        data = self.act_poloidal[start:end].mean(axis=2)
        # im = self.ax17.contourf(np.arange(16), np.arange(len(data)), data, levels=15, cmap='viridis')
        im = self.ax17.contourf(np.arange(len(data)), np.arange(16), data.T, levels=15, cmap='viridis')
        self.ax17.set_ylabel('Time offset', fontsize=9)
        self.ax17.set_xlabel('S_θ', fontsize=9)
        self.ax17.set_title('Fig. (17): S_θ at time₂', fontsize=10)
        self.add_colorbar(self.ax17, im, 'ax17')
        self.ax17.tick_params(labelsize=8)
    
    def plot_fig18(self):
        """Fig 18: Statistics at time2"""
        window_idx = self.time_ds_to_window_idx(self.time2_idx)
        start = max(0, window_idx - 16)
        end = min(len(self.act_poloidal), window_idx + 16)
        data = self.act_poloidal[start:end].mean(axis=2)
        mean_val = data.mean(axis=1)
        std_val = data.std(axis=1)
        y_axis = np.arange(len(data))
        self.ax18.plot(y_axis, mean_val, 'bs-', label='μ^θ', markersize=4)
        self.ax18.plot(y_axis, std_val, 'b--', label='σ^θ', linewidth=1.5)
        self.ax18.set_ylabel('Value', fontsize=9)
        self.ax18.set_xlabel('Position', fontsize=9)
        self.ax18.set_title('Fig. (18): μ^θ, σ^θ', fontsize=10)
        self.ax18.legend(fontsize=8)
        self.ax18.grid(True, alpha=0.3)
        self.ax18.tick_params(labelsize=8)
    
    def plot_fig19(self):
        """Fig 19: Correlation poloidal"""
        window_idx1 = self.time_ds_to_window_idx(self.time1_idx)
        start1 = max(0, window_idx1 - 16)
        end1 = min(len(self.act_poloidal), window_idx1 + 16)
        data1 = self.act_poloidal[start1:end1].mean(axis=2)
        mean1 = data1.mean(axis=1)
        std1 = data1.std(axis=1)
        
        window_idx2 = self.time_ds_to_window_idx(self.time2_idx)
        start2 = max(0, window_idx2 - 16)
        end2 = min(len(self.act_poloidal), window_idx2 + 16)
        data2 = self.act_poloidal[start2:end2].mean(axis=2)
        mean2 = data2.mean(axis=1)
        std2 = data2.std(axis=1)
        
        self.ax19.plot(std1, mean1, 'r+', alpha=0.7, markersize=7, mew=2, label='time₁')
        self.ax19.plot(std2, mean2, 'bx', alpha=0.7, markersize=7, mew=2, label='time₂')
        self.ax19.plot([0, 0.5], [0, 0.5], 'k:', alpha=0.5)
        self.ax19.set_xlabel('σ^θ', fontsize=9)
        self.ax19.set_ylabel('μ^θ', fontsize=9)
        self.ax19.set_title('Fig. (19): μ^θ vs σ^θ', fontsize=10)
        self.ax19.legend(fontsize=8)
        self.ax19.grid(True, alpha=0.3)
        self.ax19.set_xlim([0, 0.5])
        self.ax19.set_ylim([0, 0.5])
        self.ax19.tick_params(labelsize=8)


def main():
    """Main function to run the GUI"""
    print("="*70)
    print("Plasma Analysis GUI - TensorFlow CNN Implementation")
    print("="*70)
    
    root = tk.Tk()
    app = PlasmaAnalysisGUI(root)
    
    print("\n" + "="*70)
    print("GUI is ready! Use the interface to:")
    print("  1. Select Time 1 and Time 2 by clicking on Fig. (1)")
    print("  2. Select Radial Location by clicking on Fig. (4)")
    print("  3. View the CNN-based analysis results in all 19 figures")
    print("="*70 + "\n")
    
    root.mainloop()


if __name__ == '__main__':
    main()
