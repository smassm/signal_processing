import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import resample
from scipy.signal import welch
from scipy.special import erfc
input_file = r"C:\Users\alisa\Desktop\term6\digcom\digcom_project\voice_1.wav"
output_file = r"C:\Users\alisa\Desktop\term6\digcom\digcom_project\voice_processed.wav"
output_file_reconstructed_best = r"C:\Users\alisa\Desktop\term6\digcom\digcom_project\voicegood.wav"
output_file_reconstructed_worst = r"C:\Users\alisa\Desktop\term6\digcom\digcom_project\voicebad.wav"
audio, fs = sf.read(input_file)
info = sf.info(input_file)


print("=" * 50)
print("Original Audio")
print("=" * 50)
print("Sampling Rate :", fs)
print("Shape         :", audio.shape)
print()

print("=" * 50)
print("Pre Processing")
print("=" * 50)
if audio.ndim == 2:
    print("Stereo detected.")
    print("Converting to mono\n")

    audio = np.mean(audio, axis=1)

else:
    print("Audio is already mono.\n")

target_fs = 16000

if fs != target_fs:

    print(f"Resampling from {fs} Hz to {target_fs} Hz...\n")

    number_of_samples = int(len(audio) * target_fs / fs)

    audio = resample(audio, number_of_samples)

    fs = target_fs

else:

    print("Sampling rate already 16 kHz.\n")

# Normalize


max_value = np.max(np.abs(audio))

audio = audio / max_value
print(audio.min(), audio.max())
print("Audio normalized.")
print()
# Save Processed Audio

sf.write(output_file,
         audio,
         fs,
         subtype="PCM_16")

# Final Report


info = sf.info(output_file)

print("=" * 50)
print("Processed Audio")
print("=" * 50)

print("Sampling Rate :", info.samplerate)
print("Channels      :", info.channels)
print("Subtype       :", info.subtype)
print("Duration      :", len(audio)/fs, "seconds")
print("Minimum       :", np.min(audio))
print("Maximum       :", np.max(audio))

print("\nSaved to:")
print(output_file)

print("=" * 50)
print(" UNIFORM QUANTIZATION")
print("=" * 50)
def uniform_quantizer(x, B):

    # Number of quantization levels
    L = 2 ** B

    # Quantization step size
    delta = 2 / L

    # Quantization index
    index = np.floor((x + 1) / delta)
    index = np.clip(index, 0, L - 1)
    x_hat = -1 + (index + 0.5) * delta

    return x_hat, index,delta
uniform_sqnr = {}
mulaw_sqnr = {}
for B in [2, 4, 8]:

    print("\n" + "=" * 50)
    print(f"Uniform Quantization ({B} bits)")
    print("=" * 50)

    # Quantize signal
    quantized_signal, indices, delta = uniform_quantizer(audio, B)
    print(quantized_signal.min(), quantized_signal.max())
    error = audio - quantized_signal
    plt.figure(figsize=(8, 5))
    plt.hist(error, bins=50)
    plt.title(f"Quantization Error Histogram ({B} bits)")
    plt.xlabel(r"Error $e[n]=x[n]-\hat{x}[n]$")
    plt.ylabel("Number of Samples")
    plt.grid(True)
    plt.show()
    # Save reconstructed audio
    sf.write(
        fr"C:\Users\alisa\Desktop\term6\digcom\digcom_project\uniform_{B}bit.wav",
        quantized_signal,
        fs,
        subtype="PCM_16"
    )

    # Mean Square Error
    mse = np.mean((audio - quantized_signal) ** 2)

    # Signal Power
    signal_power = np.mean(audio ** 2)

    # Noise Power
    noise_power = np.mean((audio - quantized_signal) ** 2)

    # SQNR
    sqnr = 10 * np.log10(signal_power / noise_power)
    uniform_sqnr[B] = sqnr
    print(f"Levels        : {2**B}")
    print(f"Delta         : {2/(2**B):.6f}")
    print(f"MSE           : {mse:.8f}")
    print(f"SQNR          : {sqnr:.2f} dB")
print("=" * 50)
def mu_law_compress(x, mu=255):
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
def mu_law_expand(y, mu=255):
    return np.sign(y) * ((1 + mu) ** abs(y) - 1) / mu
print("=" * 50)
print("MU-LAW QUANTIZATION")
print("=" * 50)

for B in [2, 4, 8]:

    print("\n" + "=" * 50)
    print(f"Mu-Law Quantization ({B} bits)")
    print("=" * 50)
    # Compress

    compressed = mu_law_compress(audio)
    # Uniform quantization

    compressed_q, indices, delta = uniform_quantizer(compressed, B)

    # Expand
    reconstructed = mu_law_expand(compressed_q)

    # Save reconstructed audio
    sf.write(
        fr"C:\Users\alisa\Desktop\term6\digcom\digcom_project\mulaw_{B}bit.wav",
        reconstructed,
        fs,
        subtype="PCM_16"
    )
    # MSE

    mse = np.mean((audio - reconstructed) ** 2)

    # SQNR
    signal_power = np.mean(audio ** 2)
    noise_power = mse
    sqnr = 10 * np.log10(signal_power / noise_power)
    mulaw_sqnr[B] = sqnr
    print(f"Levels        : {2**B}")
    print(f"MSE           : {mse:.8f}")
    print(f"SQNR          : {sqnr:.2f} dB")

print("\n")
print("="*60)
print("Comparison")
print("="*60)

print(f"{'B':<5}{'Uniform':<15}{'Mu-Law':<15}{'Difference':<15}")

for B in [2,4,8]:
    diff = mulaw_sqnr[B] - uniform_sqnr[B]
    print(f"{B:<5}{uniform_sqnr[B]:<15.2f}{mulaw_sqnr[B]:<15.2f}{diff:<15.2f}")
print("="*60)
print("convert to bitstream")
mu = 255
B = 8

compressed = mu_law_compress(audio, mu)

compressed_q, mu_indices, delta = uniform_quantizer(compressed,B)

bitstream = np.unpackbits(mu_indices.astype(np.uint8))

Rb = fs * B

print("Bit rate =", Rb, "bps")
print("Number of samples =", len(mu_indices))
print("Number of bits =", len(bitstream))
print(bitstream[0:20])
print("="*60)
print("Polar NRZ  , Polar RZ , Manchester")
A = 1
samples_per_bit = 10

nrz = np.repeat(np.where(bitstream == 1, A, -A),samples_per_bit)
rz = np.zeros(len(bitstream) * samples_per_bit)

half = samples_per_bit // 2

for i, bit in enumerate(bitstream):

    if bit == 1:
        rz[i*samples_per_bit : i*samples_per_bit + half] = A
    else:
        rz[i*samples_per_bit : i*samples_per_bit + half] = -A
manchester = np.zeros(
    len(bitstream) * samples_per_bit
)

half = samples_per_bit // 2

for i, bit in enumerate(bitstream):

    start = i * samples_per_bit

    if bit == 1:
        manchester[start:start+half] = A
        manchester[start+half:start+samples_per_bit] = -A

    else:
        manchester[start:start+half] = -A
        manchester[start+half:start+samples_per_bit] = A
bits_to_show = 20
N = bits_to_show * samples_per_bit
plt.figure(figsize=(12,3))
plt.plot(nrz[:N], drawstyle='steps-post')
plt.title("NRZ Polar")
plt.grid()
plt.show()

plt.figure(figsize=(12,3))
plt.plot(rz[:N] , drawstyle='steps-post')
plt.title("RZ Polar")
plt.grid()
plt.show()

plt.figure(figsize=(12,3))
plt.plot(manchester[:N] , drawstyle='steps-post')
plt.title("Manchester")
plt.grid()
plt.show()

line_fs = Rb * samples_per_bit
f_nrz, psd_nrz = welch(
    nrz,
    fs=line_fs,
    nperseg=4096
)
plt.figure(figsize=(10,5))
plt.semilogy(f_nrz, psd_nrz)
plt.title("NRZ PSD")
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD")
plt.grid()
plt.show()
f_rz, psd_rz = welch(
    rz,
    fs=line_fs,
    nperseg=4096
)

plt.figure(figsize=(10,5))
plt.semilogy(f_rz, psd_rz)
plt.title("RZ PSD")
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD")
plt.grid()
plt.show()

f_man, psd_man = welch(
    manchester,
    fs=line_fs,
    nperseg=4096
)

plt.figure(figsize=(10,5))
plt.semilogy(f_man, psd_man)
plt.title("Manchester PSD")
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD")
plt.grid()
plt.show()

threshold_null = np.max(psd_nrz) * 1e-4

idx_null = np.where(psd_nrz < threshold_null)[0][0]

BW_null_nrz = f_nrz[idx_null]

print("First spectral null for NRZ ≈", BW_null_nrz)

threshold_null = np.max(psd_rz) * 1e-4

idx_null = np.where(psd_rz < threshold_null)[0][0]

BW_null_rz = f_rz[idx_null]

print("First spectral null for RZ ≈", BW_null_rz)
start_idx = np.argmax(psd_man)

idx_null = start_idx + np.where(psd_man[start_idx:] < threshold_null)[0][0]

BW_null_man = f_man[idx_null]

print("Band width of Manchester is :",BW_null_man)
print("The average of NRZ :",np.mean(nrz))
print("The average of RZ :" , np.mean(rz))
print("The average of Manchester :",np.mean(manchester))
print("=" * 50)

Ts = 1 / line_fs
Eb_nrz = np.sum(nrz**2) * Ts / len(bitstream)
Eb_rz = np.sum(rz**2) * Ts / len(bitstream)
Eb_man = np.sum(manchester**2) * Ts / len(bitstream)
print("Eb of NRZ", Eb_nrz)
print("Eb of RZ", Eb_rz)
print("Eb of Manchester :", Eb_man)

EbN0_dB_values = [-5, 0, 5, 10, 15, 20]
ber_nrz_list = []
ber_rz_list = []
ber_man_list = []
threshold = 0
h_nrz = np.ones(samples_per_bit)
h_rz = np.concatenate([
    np.ones(samples_per_bit//2),
    np.zeros(samples_per_bit - samples_per_bit//2)
])

h_rz = h_rz[::-1]

h_man = np.concatenate([
    -np.ones(samples_per_bit//2),
    np.ones(samples_per_bit - samples_per_bit//2)
])


Tb = 1 / Rb

ber_theory = []


for EbN0_dB in EbN0_dB_values:
    EbN0_linear = 10**(EbN0_dB / 10)

    Pb = 0.5 * erfc(np.sqrt(EbN0_linear))
    ber_theory.append(Pb)
    N0_nrz = Eb_nrz / EbN0_linear
    N0_rz = Eb_rz / EbN0_linear
    N0_man = Eb_man / EbN0_linear
    var_nrz = N0_nrz * line_fs / 2
    var_rz = N0_rz * line_fs / 2
    var_man = N0_man * line_fs / 2
    noise_nrz = np.sqrt(var_nrz) * np.random.randn(len(nrz))
    noise_rz = np.sqrt(var_rz) * np.random.randn(len(rz))
    noise_man = np.sqrt(var_man) * np.random.randn(len(manchester))
    rx_nrz = nrz + noise_nrz
    rx_rz = rz + noise_rz
    rx_man = manchester + noise_man



    mf_out_nrz = np.convolve(rx_nrz, h_nrz, mode='same')
    mf_out_rz = np.convolve(rx_rz, h_rz, mode='same')
    mf_out_man = np.convolve(rx_man, h_man, mode='same')
    sample_indices = np.arange(
        samples_per_bit // 2,
        len(mf_out_nrz),
        samples_per_bit
    )
    # sample per bit is 10 so we are getting 9,19,29,39,... , Tb,2Tb,3Tb,...

    samples_nrz = mf_out_nrz[sample_indices]
    samples_rz = mf_out_rz[sample_indices]
    samples_man = mf_out_man[sample_indices]


    detected_bits_nrz = (samples_nrz > threshold).astype(np.uint8)
    detected_bits_rz = (samples_rz > threshold).astype(np.uint8)
    detected_bits_man = (samples_man > threshold).astype(np.uint8)
    N = min(len(bitstream), len(detected_bits_nrz))
    ber_nrz = np.sum(bitstream[:N] != detected_bits_nrz[:N]) / N
    ber_rz = np.sum(bitstream[:N] != detected_bits_rz[:N]) / N
    ber_man = np.sum(bitstream[:N] != detected_bits_man[:N]) / N
    ber_nrz_list.append(ber_nrz)
    ber_rz_list.append(ber_rz)
    ber_man_list.append(ber_man)
    if EbN0_dB == -5:
        detected_bits_minus5 = detected_bits_nrz.copy()
    if EbN0_dB == 20:
        detected_bits_20 = detected_bits_nrz.copy()
print("Eb/N0     Theory       NRZ          RZ           Manchester")

for i in range(len(EbN0_dB_values)):
    print(
        f"{EbN0_dB_values[i]:>4} dB   "
        f"{ber_theory[i]:.6f}   "
        f"{ber_nrz_list[i]:.6f}   "
        f"{ber_rz_list[i]:.6f}   "
        f"{ber_man_list[i]:.6f}"
    )
plt.figure(figsize=(8,5))

plt.semilogy(EbN0_dB_values, ber_nrz_list, 'o-', label='Polar NRZ')
plt.semilogy(EbN0_dB_values, ber_rz_list, 's-', label='Polar RZ')
plt.semilogy(EbN0_dB_values, ber_man_list, '^-', label='Manchester')
plt.semilogy(
    EbN0_dB_values,
    ber_theory,
    'k--',
    linewidth=2,
    label='Theoretical'
)
plt.grid(True, which='both')
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("BER")
plt.title("BER Performance")
plt.legend()
plt.show()
