from config import hf_apikey
import requests
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
model = "stabilityai/stable-diffusion-xl-base-1.0"
url = f"https://router.huggingface.co/hf-inference/models/{model}"
headers = {
    'Authorization': f'Bearer {hf_apikey}',
    'Accept': 'image/png'
}

def generate_image(prompt):
    r = requests.post(url, headers = headers, json = {'inputs': prompt})
    if r.status_code != 200:
        raise Exception(f'Error {r.status_code}: {r.text}')
    return Image.open(BytesIO(r.content)).convert('RGB')

def post_process(img):
    img = ImageEnhance.Brightness(img).enhance(1.2)
    img = ImageEnhance.Contrast(img).enhance(1.3)
    return img.filter(ImageFilter.GaussianBlur(2))

def main():
    print('Text to Image Generator. Type exit to quit')
    while True:
        prompt = input('Enter image description')
        if prompt.lower() == 'exit':
            break
        try:
            print('Generating Image...')
            img = post_process(generate_image(prompt))
            img.show()
            if input('Save Image? (Yes/No)').lower() == 'yes':
                name = input('File name: ')
                img.save(f'{name}.png')
        except Exception as e:
            print('Error', e)
main()