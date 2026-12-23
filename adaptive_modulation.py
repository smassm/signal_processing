import subprocess

input_file = r"F:\ali\New folder (2)\Hotline bling (Piano Cover).mp3"
output_file = r"F:\ali\New folder (2)\Hotline_bling_louder_2s_to_60s.mp3"

subprocess.run([
    "ffmpeg",
    "-y",
    "-ss", "2",
    "-to", "60",
    "-i", input_file,

    # Make it louder while keeping peaks controlled
    "-af", "loudnorm=I=-10:TP=-1.0:LRA=7",

    "-c:a", "libmp3lame",
    "-b:a", "320k",

    output_file
], check=True)

print("Done!")
print(f"Saved as: {output_file}")