# %% [markdown]
# # Signal Processing Experiment - Part 3

# %% [markdown]
# ***************************************************

# %% [markdown]
# Please Note:  
# In some places you will see the line "if __name__ == "__main__":" in the code.  
# It enables to conviniently use the code generated here in the notebook of the next meeting's session.  
# **Feel Free to ignore it, but don't delete it.**

# %% [markdown]
# Before running the code in this file, make sure that you are **activating the enviourment** in which the following packages are installed.

# %% [markdown]
# ***************************************************

# %% [markdown]
# **Definitions and Imports:**

# %%
####################################
## DO NOT EDIT THIS CODE SECTION
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import find_peaks, freqz, firwin, filtfilt
from scipy.ndimage import median_filter
from scipy.io import loadmat
from math import pi
# For displaying interactive plots in the notebook
# %matplotlib widget
####################################

# %% [markdown]
# **Useful functions:**

# %%
####################################
## DO NOT EDIT THIS CODE SECTION
def read_heart_file(string) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    dictionary = loadmat(string,appendmat=False)
  
    sig1 = np.array([i[0] for i in dictionary['ecg']])
    sig2 = np.array([i[0] for i in dictionary['ppg']])
    r_flag = np.array([i[0] for i in dictionary['r_peaks_flag']])
    fs = dictionary['fs'][0][0]
           
    return sig1,sig2,r_flag,fs

def convert_gt_to_estimated_grid(estimated_hr_x:np.ndarray, ground_truth_hr_x:np.ndarray, ground_truth_hr_y:np.ndarray) -> np.ndarray:
    gt_on_estimated_grid_y = np.interp(estimated_hr_x ,ground_truth_hr_x, ground_truth_hr_y)
    return gt_on_estimated_grid_y

def plot_spectrogram(signal: np.ndarray, winlen: int, sampling_freq: int, title: str, zoomtofreq=None) -> None:
    fig = plt.figure()
    plt.specgram(signal, NFFT=winlen, Fs=sampling_freq, window=np.hamming(winlen), noverlap=int(np.floor(0.75*winlen)), cmap='jet', vmin=-100)
    plt.colorbar()
    if zoomtofreq is not None:
        plt.ylim(0,zoomtofreq)
    plt.xlabel('Time [Sec]')
    plt.ylabel('Frequency [Hz]')
    plt.title(title)
    
    plt.tight_layout()
    plt.show()

def basic_plot(x, y, xlabel='', ylabel='', title='', datatipenable=False, grid=True) -> None:
    fig = plt.figure()
    line, = plt.plot(x, y)
    y_range = np.max(y)-np.min(y)
    plt.axis([x[0], x[x.size-1], np.min(y)-0.1*y_range, np.max(y)+0.1*y_range])    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if(grid):
        plt.grid()
    plt.title(title)
    plt.locator_params(axis='x',tight='true')
    
def basic_plot2(x1, y1, x2, y2, xlabel='', ylabel='', title='', datalabel1='', datalabel2='',grid=True):
    fig = plt.figure()
    line1, = plt.plot(x1, y1)
    line2, = plt.plot(x2, y2)
    y_max = np.maximum(np.max(y1),np.max(y2))
    y_min = np.minimum(np.min(y1), np.min(y2))
    y_range = y_max-y_min
    x_max = np.maximum(np.max(x1),np.max(x2))
    x_min = np.minimum(np.min(x1), np.min(x2))    
    plt.axis([x_min, x_max, y_min-0.1*y_range, y_max+0.1*y_range])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if(grid):
        plt.grid()
    plt.title(title)
    plt.locator_params(axis='x',tight='true')    
    plt.legend([line1, line2], [datalabel1, datalabel2])
####################################

# %% [markdown]
# ************************************************************

# %% [markdown]
# **Open the 'SP-Booklet Part 3+4' PDF file and read the theoretical background.   
# Then, do the experiment according to the instructions in Chapter 4 (meeting 3) and answer them in a document.  
# Use the following code sections, in order to get results.  
# ==> 3 dots mark a missing code that needs to be completed.**

# %% [markdown]
# ## Section 3.1

# %% [markdown]
# According to your ID numbers, load the chosen file.  

# %%
id_digit = 6 # insert your ID digit

# load speech signal
heartfilename = 'heart'+str(id_digit)+'.mat'
ecg, ppg, r_flag, fs = read_heart_file(heartfilename)
print(f'The length of the recordings is {ecg.size} samples and {ecg.size/fs} seconds')
print(f'The sampling frequency is {fs} Hz')

# %% [markdown]
# Copy your implementation of the function 'create_time_vector' and 'create_freq_vector' from your 'Prep3.ipynb' file.

# %%
def create_time_vector(vector_length: int, sampling_freq: int, start_time: float=0) -> np.ndarray:
    dt = 1/sampling_freq
    return np.arange(start=0, stop=vector_length, step=1)*dt + start_time

def create_freq_vector(signal_length: int, sampling_freq: int, only_positive_half: bool=True) -> np.ndarray:
    fvec = np.arange(0,signal_length)*(sampling_freq/signal_length)
    if only_positive_half:
        return fvec[:signal_length//2]
    else:
        return fvec

# %% [markdown]
# ************************************************************

# %% [markdown]
# ## Section 3.2

# %% [markdown]
# Plot the ECG and PPG signals using 'create_time_vector' and 'basic_plot' functions.

# %%
if __name__ == "__main__":
    ecg, ppg, r_flag, fs = read_heart_file(f'heart{id_digit}.mat')
    tvec = create_time_vector(ecg.size, fs)
    basic_plot(tvec, ecg, 'time [sec]', 'Amplitude [-]', 'ECG Signal') # ecg
    basic_plot(tvec, ppg, 'time [sec]', 'Amplitude [-]', 'PPG Signal') # ppg

    print(f"Length of recording is {(1/fs)*ecg.size} seconds")

# %% [markdown]
# For each signal, define a section and present it in graph.

# %%
if __name__ == "__main__":
    
    section_length = 2000 # in samples 
    section_indexes = np.arange(ecg.size//2 - section_length//2, ecg.size//2 + section_length//2) # complete start and end indexes
    # print(section_indexes.size)
    tvec_section = tvec[section_indexes]
    basic_plot(tvec_section, ecg[section_indexes], 'time [sec]', 'Amplitude', 'EKG Signal') # ecg
    basic_plot(tvec_section, ppg[section_indexes], 'time [sec]', 'Amplitude', 'PPG Signal') # ppg

# %% [markdown]
# Plot the spectrograms of the ECG and PPG signals using 'plot_spectrogram' function.

# %%
if __name__ == "__main__":
    
    N = 4096     # frame's length
    plot_spectrogram(ecg, N, fs, 'ECG Spectrogram') # ecg
    plot_spectrogram(ecg, N, fs, 'ECG Spectrogram - zoom to 15 Hz', zoomtofreq = 15) # ecg
    
    plot_spectrogram(ppg, N, fs, 'PPG Spectrogram') # ppg
    plot_spectrogram(ppg, N, fs, 'PPG Spectrogram - zoom to 15 Hz', zoomtofreq = 15) # ppg

# %% [markdown]
# Plot the ECG signal with the 'R' peaks as + markers on the signal.

# %%
if __name__ == "__main__":
    
    basic_plot(tvec, ecg, 'Time [Sec]', 'Amplitude', 'ECG signal R peaks')
    r_peaks_times = tvec[r_flag == 1]
    r_peaks_value = ecg[r_flag == 1]
    plt.plot(r_peaks_times, r_peaks_value, 'r+', markersize=10)

# %% [markdown]
# Calculate the real heart rate along the record.

# %%
def calc_hr_ground_truth(r_flag: np.ndarray, sampling_freq: int) -> tuple[np.ndarray, np.ndarray]:
    # get the 'r-peak' times (in sec)
    tvec = create_time_vector(r_flag.size, fs)
    r_peaks_times = tvec[r_flag == 1]
    
    # calculate the r-r durations (tR-R in sec)
    hr_beat_durations = np.diff(r_peaks_times)
    
    # translate tR-R durations to bpm units
    bpm_ground_truth = 60/hr_beat_durations
    
    # return the bpm period values and the center time for each period
    bpm_ground_truth_times_vec = (r_peaks_times[:-1]+r_peaks_times[1:])/2
    return (bpm_ground_truth, bpm_ground_truth_times_vec)

# %%
if __name__ == "__main__":
    bpm_ground_truth, bpm_ground_truth_times_vec = calc_hr_ground_truth(r_flag, fs)
    av_bpm = np.mean(bpm_ground_truth)
    var_bpm = np.var(bpm_ground_truth)
    basic_plot(bpm_ground_truth_times_vec, bpm_ground_truth, 'Time [sec]', 'Heart Rate [BPM]', 'Pulse Rate wrt Time')
    print(f'The average heart rate is {int(np.round(av_bpm))} BPM')
    print(f'The standard deviation of the heart rate is {int(np.round(np.sqrt(var_bpm)))} BPM')

# %% [markdown]
# ************************************************************

# %% [markdown]
# ## Section 3.4

# %% [markdown]
# Calculate the integer number of frames that are contained in the recording.

# %%
if __name__ == "__main__":
    N = 4096             # frame's length
    Nframes = ppg.size/N       # number of frames
    print(f'Current length of recording is {ppg.size} samples and {ppg.size/fs} seconds')
    print(f'The recording contains {int(Nframes)} frames')

# %% [markdown]
# Run the cell

# %%
def correlate(x, y):
    L = len(x)
    AC = np.zeros(2*L-1)
    
    # calcute negative lags
    for tau in range(-(L-1), 0):
        AC[tau+(L-1)] = np.sum(x[:tau] * y[-tau:])
    
    # calcute zero lag
    AC[L-1] = np.sum(x * y) 

    # calcute positive lags
    for tau in range(1, L):
        AC[tau+(L-1)] = np.sum(x[tau:] * y[:-tau])
    return AC

# %% [markdown]
# Choose a segment and calculate its auto-correlation function. Plot the signal and the AC function.

# %%
if __name__ == "__main__":
    # choose an example segment
    seg_ind = 25
    ppg_seg = ppg[N*seg_ind:N*(seg_ind+1)]
    ppg_seg_corrected = ppg_seg - np.mean(ppg_seg)
    ppg_seg_tvec = tvec[N*seg_ind:N*(seg_ind+1)] # sec
    print(f'The index of the segment is: {seg_ind}')
    print(f'The time of the segment is: {ppg_seg_tvec[0]} to {ppg_seg_tvec[N-1]} seconds, from the start of the recording')
    basic_plot(ppg_seg_tvec, ppg_seg_corrected, 'Time [sec]', 'Amplitude', f'Segment {seg_ind}')
    
    # calculate the auto-correlation of the segment and present it
    ppg_ac = correlate(ppg_seg_corrected, ppg_seg_corrected)
    x_ac = np.arange(0, ppg_ac.size)
    basic_plot((x_ac-ppg_seg.size+1), ppg_ac[x_ac], 'Lags', 'Autocorelation', f'Autocorrelation of segment {seg_ind}')
   

# %% [markdown]
# Copy the code from the 'correlate' function implementation (two cells ago).  
# Replace 'np.sum' with 'np.mean' in order to implement the 'unbiased-correlation' function.

# %%
def correlate_unbiased(x, y):
    L = len(x)
    AC = np.zeros(2*L-1)

    # calcute negative lags
    for tau in range(-(L-1), 0):
        AC[tau+(L-1)] = np.mean(x[:tau] * y[-tau:])

    # calcute zero lag
    AC[L-1] = np.mean(x * y) 

    # calcute positive lags
    for tau in range(1, L):
        AC[tau+(L-1)] = np.mean(x[tau:] * y[:-tau])
        
    return AC     


# %%
if __name__ == "__main__":
    # present the unbiased correlation of the example signal
    ppg_ac_unbiased = correlate_unbiased(ppg_seg_corrected, ppg_seg_corrected)
    basic_plot((x_ac-ppg_seg.size+1), ppg_ac_unbiased[x_ac], 'Lags', 'Autocorelation', f'Unbiased Autocorrelation of segment {seg_ind}') 

# %% [markdown]
# Copy the code from the 'correlate_unbiased' function implementation above.  
# Replace the '*' operator with '-' operator to implement the 'amdf' function.
# Apply 'np.abs' to the calculated difference.

# %%
def amdf(x, y):
    L = len(x)
    AC = np.zeros(2*L-1)

    # calcute negative lags
    for tau in range(-(L-1), 0):
        AC[tau+(L-1)] = np.mean(np.abs(x[:tau] - y[-tau:]))

    # calcute zero lag
    AC[L-1] = np.mean(np.abs(x - y)) 
    
    # calcute positive lags
    for tau in range(1, L):
        AC[tau+(L-1)] = np.mean(np.abs(x[tau:] - y[:-tau]))
    return AC     


# %%
if __name__ == "__main__":
    # present the amdf of the example signal
    ppg_ac_amdf = amdf(ppg_seg, ppg_seg)
    basic_plot((x_ac-ppg_seg.size+1), ppg_ac_amdf[x_ac], 'Lags', 'Autocorelation', f'AMDF Autocorrelation of segment {seg_ind}')

# %% [markdown]
# ************************************************************

# %% [markdown]
# ## Section 3.5
# Copy your implementation of 'pitch_detect_corr' from Prep3.ipynb file.  
# Update the code according to the instructions in the booklet.

# %%
def hr_detect_corr(signal: np.ndarray, sampling_freq: int) -> float:
    # limit the range of pitch frequencies
    pitch_f_max = 180/60 # [Hz]
    pitch_f_min = 30/60 # [Hz]
    idx_max = int(np.round(sampling_freq / pitch_f_min)) # samples
    idx_min = int(np.round(sampling_freq / pitch_f_max)) # samples

    # calculate auto-correlation function and use the right (positive) half
    signal_ac = correlate(signal, signal)
    signal_ac_positive_half = signal_ac[(len(signal)-1):]
    # look for peaks only in the valid range
    peaks_locations, _ = find_peaks(signal_ac_positive_half[idx_min:idx_max]) 
    peaks_indices = idx_min+peaks_locations

    peaks_values = signal_ac_positive_half[peaks_indices]
    # check if any peaks were found
    if(len(peaks_values) > 0):
        return 60/((1/sampling_freq)*peaks_indices[np.argmax(peaks_values)])
    else:
        return 0

# %% [markdown]
# Use 'hr_detect_corr' on the PPG segment 

# %%
if __name__ == "__main__":
    hr = hr_detect_corr(ppg_seg_corrected, fs)
    print(f'The calculated heart-rate in the segment is {np.round(hr,2)} BPM')

# %% [markdown]
# ************************************************************

# %% [markdown]
# ## Section 3.6

# %%
def hr_detect_corr_full(signal:np.ndarray, winlen:int, sampling_freq:int)-> (np.ndarray):
  Nframes = int(np.floor(signal.size/winlen))
  hr = np.zeros(Nframes)
  for i in range(Nframes):
    segment = signal[i*winlen:(i+1)*winlen]
    segment_improved = segment - np.mean(segment) # complete code - if needed
    hr[i] = hr_detect_corr(segment_improved, sampling_freq)
  return hr

def calc_hr_ground_truth_per_segment(r_flag: np.ndarray, winlen:int, sampling_freq: int) -> np.ndarray:
    Nframes = int(np.floor(r_flag.size/winlen))
    hr = np.zeros(Nframes)
    for i in range(Nframes):
        segment = r_flag[i*winlen:(i+1)*winlen]
        tmp_hr,_ = calc_hr_ground_truth(segment, sampling_freq)
        hr[i] = np.mean(tmp_hr)
    return hr

# %% [markdown]
# Use the function 'hr_detect_corr_full' to estimate the heart rate over the whole recording.  
# Compare to the "ground truth" values you calcuated earlier, and calculate the quality measure.

# %%
if __name__ == "__main__":
    estimated_hr_vec = hr_detect_corr_full(ppg, N, fs)
    estimated_hr_tvec = create_time_vector(estimated_hr_vec.size, fs/N,(N/fs)/2)
    true_hr_vec = calc_hr_ground_truth_per_segment(r_flag, N, fs)  # create 'ground-truth' vector aligned with frames    
    
    # plot the estimated heart-rate values along with the true values
    basic_plot2(estimated_hr_tvec, estimated_hr_vec, estimated_hr_tvec, true_hr_vec, 'Time [sec]', 'Heart Rate [BPM]','estimated vs ground truth',
                'estimated','ground_truth')
    
    # calculate the MAE grade
    MAE_res = np.mean(np.abs(true_hr_vec - estimated_hr_vec))
    print(f'The mean absolute error is {np.round(MAE_res,2)} BPM')

# %% [markdown]
# Find the indices of the segments where the HR estimation failed

# %%
def find_outlier_segments(estimated_hr_vec: np.ndarray, true_hr_vec: np.ndarray, dist_th) -> np.ndarray:
    estimated_vs_true_dist = np.abs(estimated_hr_vec - true_hr_vec)
    greater_than_th_flag = (estimated_vs_true_dist >= dist_th)
    greater_than_th_indexes = np.nonzero(greater_than_th_flag)[0]
    return greater_than_th_indexes

# %%
if __name__ == "__main__":
    # find segments that were not estimated correctely and print a list of indexes
    bad_frame_index_array = find_outlier_segments(estimated_hr_vec, true_hr_vec, 20)
    print(f'The indexes of the frames with wrong estimation are: {bad_frame_index_array}')

# %%
if __name__ == "__main__":
    bad_frame_index1 = 24 # choose index from the available options
    # isolate the frame and process it the same as is done in 'hr_detect_corr_full'
    ppg_bad_seg1 = ppg[N*bad_frame_index1:N*(bad_frame_index1+1)] # isolate
    ppg_bad_seg1 = ppg_bad_seg1 - np.mean(ppg_bad_seg1) # pre-process
    ppg_bad_seg1_processed = correlate(ppg_bad_seg1,ppg_bad_seg1) # autocorrelation / unbiased autocorrelation / amdf
    
    tvec1 = (1/fs)*np.arange(N*bad_frame_index1, N*(bad_frame_index1+1))
    basic_plot(tvec1, ppg_bad_seg1, 'Time [sec]', 'Amplitude', f'Segment {bad_frame_index1}') # plot ppg segment
    basic_plot(np.arange(0,ppg_bad_seg1_processed.size) - ppg_bad_seg1_processed.size//2, ppg_bad_seg1_processed,'Lags', 'Autocorelation', f'Autocorrelation of segment {bad_frame_index1}') # plot the ac
    
    bad_frame_index2 = 32 # choose index from the available options
    # isolate the frame and process it the same as is done in 'hr_detect_corr_full'
    ppg_bad_seg2 = ppg[N*bad_frame_index2:N*(bad_frame_index2+1)] # isolate
    ppg_bad_seg2 = ppg_bad_seg2 - np.mean(ppg_bad_seg2) # pre-process
    ppg_bad_seg2_processed = correlate(ppg_bad_seg2,ppg_bad_seg2) # autocorrelation / unbiased autocorrelation / amdf
    
    tvec2 = (1/fs)*np.arange(N*bad_frame_index2, N*(bad_frame_index2+1))
    basic_plot(tvec2, ppg_bad_seg2, 'Time [sec]', 'Amplitude', f'Segment {bad_frame_index2}') # plot ppg segment
    basic_plot(np.arange(0,ppg_bad_seg2_processed.size) - ppg_bad_seg2_processed.size//2, ppg_bad_seg2_processed,'Lags', 'Autocorelation', f'Autocorrelation of segment {bad_frame_index2}') # plot the ac

# %% [markdown]
# ************************************************************

# %% [markdown]
# ## Section 3.7

# %% [markdown]
# Use time-domain filtering in order to remove the un-wanted effects from the signal before HR estimation:  
# first stage - low pass filter

# %%
if __name__ == "__main__":
    firlen = 51 # number of coeffs (order 50)
    cutoff = 15/(fs/2)
    lp_fir = firwin(numtaps = firlen, cutoff = cutoff, window = 'hamming', pass_zero='lowpass')
    f, h = freqz(lp_fir, 1, fs)
    basic_plot((f/np.pi) * (fs/2), 20*np.log10(np.abs(h)), 'Frequency [Hz]', 'Amplitude [dB]', f'FIR lowpass with 15[Hz] cutoff, {firlen} taps') # plot the frequency response of the filter

    seg_start = 1000
    seg_stop = seg_start + 2000
    ppg_filtered1 = filtfilt(lp_fir,1,ppg)

    basic_plot2((1/fs)*np.arange(seg_start, seg_stop), ppg[seg_start:seg_stop], 
                (1/fs)*np.arange(seg_start, seg_stop), ppg_filtered1[seg_start:seg_stop],
                'Time [sec] ', 'Amplitude', f'Before and After filtering, ppg[{seg_start}:{seg_stop}]', 'Before', 'After')

# %% [markdown]
# Use pre-processing methods in order to remove the un-wanted effects from the signal before HR estimation

# %%
if __name__ == "__main__":

    firlen = 1023 # number of coeffs
    hp_fir = firwin(numtaps = firlen, cutoff = 0.5, fs=fs, window = 'hamming', pass_zero='highpass')
    f, h = freqz(hp_fir, 1, fs)
    basic_plot((f/np.pi) * (fs/2), 20*np.log10(np.abs(h)), 'Frequency [Hz]', 'Amplitude [dB]', f'FIR highpass with 0.5[Hz] cutoff, {firlen} taps') # plot the frequency response of the filter
    plt.xlim([0, 2])
    # ppg_clean = ppg_filtered1 - median_filter(ppg_filtered1, 50)
    ppg_clean = filtfilt(hp_fir, 1, ppg_filtered1)
           
    basic_plot(tvec, ppg, 'Time [sec]', 'Amplitude', 'PPG BEFORE lowpass and highpass') # original signal
    basic_plot(tvec, ppg_clean, 'Time [sec]', 'Amplitude', 'PPG AFTER lowpass and highpass') # clean signal

# %% [markdown]
# Re-estimate heart rate on the clean signal

# %%
if __name__ == "__main__":
    clean_estimated_hr_vec = hr_detect_corr_full(ppg_clean, N, fs)
    basic_plot2(estimated_hr_tvec, clean_estimated_hr_vec, estimated_hr_tvec, true_hr_vec, 'Time [Sec]', 'BPM', 'Heart Rate values using AC on PPG', 'AC results', 'Ground truth')
    MAE_res = np.mean(np.abs(true_hr_vec - clean_estimated_hr_vec))
    print(f'The mean absolute error is {np.round(MAE_res,2)} BPM')

# %% [markdown]
# ******************************************************

# %% [markdown]
# ## Section 3.8

# %% [markdown]
# Estimate heart rate on self-PPG records.

# %%
if __name__ == "__main__":

    # definitions
    self_rec_ppg1_file = 'PPG_matan_30.11_rest.csv' # resting
    self_rec_ppg2_file = 'PPG_matan_30.11_active.csv' # after activity
    self_rec_fs = 500
    self_rec_N = 4096

    # load and plot the data
    ppg1 = np.loadtxt(self_rec_ppg1_file, delimiter=',')
    ppg2 = np.loadtxt(self_rec_ppg2_file, delimiter=',')

    # use pre-processing, if needed
    rest_sig_after_lpf = filtfilt(lp_fir, 1, ppg1)
    rest_sig_clean = filtfilt(hp_fir, 1, rest_sig_after_lpf)

    active_sig_after_lpf = filtfilt(lp_fir, 1, ppg2)
    active_sig_clean = filtfilt(hp_fir, 1, active_sig_after_lpf)

    basic_plot(np.arange(0,ppg1.size)/self_rec_fs,ppg1,'Time [Sec]','Amplitude','PPG 1 - Resting')
    basic_plot(np.arange(0,rest_sig_clean.size)/self_rec_fs,rest_sig_clean,'Time [Sec]','Amplitude','PPG 1 - Resting (after preprocessing)')

    basic_plot(np.arange(0,ppg2.size)/self_rec_fs,ppg2,'Time [Sec]','Amplitude','PPG 2 - After activity')
    basic_plot(np.arange(0,active_sig_clean.size)/self_rec_fs,active_sig_clean,'Time [Sec]','Amplitude','PPG 2 - After activity (after preprocessing)')
    
    # extimate heart rate values
    ppg1_estimated_hr_vec = hr_detect_corr_full(rest_sig_clean, N, fs)
    ppg2_estimated_hr_vec = hr_detect_corr_full(active_sig_clean, N, fs)

    # plot the results
    basic_plot(np.arange(0,ppg1_estimated_hr_vec.size)/(self_rec_fs/self_rec_N),ppg1_estimated_hr_vec,'Time [Sec]', 'BPM', 'Heart Rate values using AC on PPG1')
    basic_plot(np.arange(0,ppg2_estimated_hr_vec.size)/(self_rec_fs/self_rec_N),ppg2_estimated_hr_vec,'Time [Sec]', 'BPM', 'Heart Rate values using AC on PPG2')
    
    resting_hr_bpm = np.round(np.mean(ppg1_estimated_hr_vec[ppg1_estimated_hr_vec > 0]))
    active_hr_bpm = np.round(np.mean(ppg2_estimated_hr_vec[ppg2_estimated_hr_vec > 0]))

    print(f'Average heart-rate value in resting is {int(resting_hr_bpm)} BPM')
    print(f'Average heart-rate value after activity is {int(active_hr_bpm)} BPM')


