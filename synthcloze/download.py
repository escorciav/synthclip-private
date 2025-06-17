import random
from pprint import pprint

from datasets import load_dataset

random.seed(42)

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("VisualCloze/Graph200K",
    cache_dir="/scratch1/users/v.castillo/cache",
    split=["train", "test"],
)

print(f"Num train instances {len(ds[0])}, Num test instances {len(ds[1])}")
# 2024-06-14...
# Num train instances 205841, Num test instances 1000

idx0, idx1 = random.randint(0, len(ds[0])-1), random.randint(0, len(ds[1])-1)
print(f"Random train instance {idx0}:")
pprint(ds[0][idx0])
# Random train instance 167621:
# {'DepthEdit': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290610>,
#  'FillEdit_image_0': None,
#  'FillEdit_image_1': None,
#  'FillEdit_image_2': None,
#  'FillEdit_image_3': None,
#  'FillEdit_image_4': None,
#  'FillEdit_meta': None,
#  'InstantStyle_image_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864291690>,
#  'InstantStyle_image_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290C10>,
#  'InstantStyle_image_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864291240>,
#  'InstantStyle_ref_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=1024x768 at 0x7FA864290850>,
#  'InstantStyle_ref_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=887x1200 at 0x7FA864290A90>,
#  'InstantStyle_ref_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=316x400 at 0x7FA8642907F0>,
#  'ReduxStyle_image_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290A60>,
#  'ReduxStyle_image_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8642904F0>,
#  'ReduxStyle_image_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290880>,
#  'ReduxStyle_ref_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=4692x3042 at 0x7FA864290A00>,
#  'ReduxStyle_ref_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=1777x2711 at 0x7FA864290D00>,
#  'ReduxStyle_ref_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=802x1247 at 0x7FA864290790>,
#  'canny': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B2E0>,
#  'collection': 'collection_2',
#  'depth': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7AB90>,
#  'description': {'category': None,
#                  'description_0': 'Set on a minimalist dining table adorned with elegant place settings, it is highlighted by the ambient glow from chic modern pendant lights.',
#                  'description_1': 'In a professional studio, under bright, even lighting, it sits prominently against a plain white background, displaying its smooth ceramic finish and perfectly fitting lid in a well-composed three-quarter view.',
#                  'description_valid': None,
#                  'item': 'Ceramic salt shaker with a removable lid.'},
#  'foreground': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B3A0>,
#  'hed': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B880>,
#  'mlsd': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B78490>,
#  'normal': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7A890>,
#  'openpose': None,
#  'quality_assessment': None,
#  'qwen_2_5_bounding_box': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290700>,
#  'qwen_2_5_mask': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8642903A0>,
#  'qwen_2_5_meta': [{'bounding_box': [212, 196, 312, 436],
#                     'caption': 'The sugared_container is a white ceramic vessel with a rounded body and a narrow neck, topped with a small, dome-shaped lid featuring a perforated surface for dispensing contents.',
#                     'color': [198, 140, 152],
#                     'name': 'sugared_container'},
#                    {'bounding_box': [331, 248, 398, 439],
#                     'caption': 'The wine glass has a long stem and a wide bowl, designed to enhance the aroma and flavor of wine.',
#                     'color': [79, 145, 129],
#                     'name': 'wine_glass'}],
#  'ref': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864C0D540>,
#  'sam2_mask': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290C40>,
#  'target': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290DF0>,
#  'uniformer': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B010>}

print(f"Random test idx {idx1}:")
pprint(ds[1][idx1])
# Random test idx 114:
# {'DepthEdit': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B880>,
#  'FillEdit_image_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA865070C40>,
#  'FillEdit_image_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8650714E0>,
#  'FillEdit_image_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA865073CA0>,
#  'FillEdit_image_3': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA865073250>,
#  'FillEdit_image_4': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B78490>,
#  'FillEdit_meta': {'description': ['A vibrant, colorful butterfly with intricate wings, resting on the wooden surface.',
#                                    'A small, round, metallic robot with glowing eyes, standing in the same position.',
#                                    'A delicate, glass flower with a iridescent hue, placed in the same spot.',
#                                    'A miniature, intricately carved wooden animal, blending seamlessly with the wooden surface.',
#                                    'A small, glowing, futuristic device with a sleek, curved design, positioned identically to the original object.'],
#                    'name': ['A vibrant, colorful butterfly with intricate wings, resting on the wooden surface.',
#                             'A small, round, metallic robot with glowing eyes, standing in the same position.',
#                             'A delicate, glass flower with a iridescent hue, placed in the same spot.',
#                             'A miniature, intricately carved wooden animal, blending seamlessly with the wooden surface.',
#                             'A small, glowing, futuristic device with a sleek, curved design, positioned identically to the original object.']},
#  'InstantStyle_image_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290670>,
#  'InstantStyle_image_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290CA0>,
#  'InstantStyle_image_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290C10>,
#  'InstantStyle_ref_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=800x571 at 0x7FA864290B20>,
#  'InstantStyle_ref_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=2175x3000 at 0x7FA864290BE0>,
#  'InstantStyle_ref_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=660x1287 at 0x7FA864291690>,
#  'ReduxStyle_image_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864290820>,
#  'ReduxStyle_image_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8EC2E3F10>,
#  'ReduxStyle_image_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8641A7E20>,
#  'ReduxStyle_ref_0': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=648x864 at 0x7FA8650635B0>,
#  'ReduxStyle_ref_1': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=1231x1280 at 0x7FA8641A4670>,
#  'ReduxStyle_ref_2': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=333x400 at 0x7FA865071B10>,
#  'canny': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B79450>,
#  'collection': 'collection_2',
#  'depth': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B78E80>,
#  'description': {'category': None,
#                  'description_0': 'Amidst the setting sun on a sprawling outdoor wooden deck, a casual gathering comes to life with it subtly perched on a mobile gaming station, surrounded by laughter and golden hour glow.',
#                  'description_1': 'In a professional studio, this item is presented against a pristine white backdrop, with uniform lighting highlighting its sleek, ergonomic shape, customizable buttons, and vibrant LED accents from a three-quarter perspective.',
#                  'description_valid': None,
#                  'item': 'A sleek, high-tech gaming accessory.'},
#  'foreground': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B79000>,
#  'hed': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B79030>,
#  'mlsd': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B640>,
#  'normal': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B5E0>,
#  'openpose': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B788B0>,
#  'quality_assessment': {'compositeStructure': 5,
#                         'imageQuality': 5,
#                         'objectConsistency': 4},
#  'qwen_2_5_bounding_box': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7A770>,
#  'qwen_2_5_mask': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B2E0>,
#  'qwen_2_5_meta': [{'bounding_box': [54, 267, 414, 428],
#                     'caption': 'The controller has a sleek black design with a textured grip and colorful buttons. It features a D-pad, analog sticks, and a set of action buttons arranged in a circular pattern.',
#                     'color': [210, 160, 36],
#                     'name': 'controller'}],
#  'ref': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8642904F0>,
#  'sam2_mask': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7B3A0>,
#  'target': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA8642906D0>,
#  'uniformer': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7FA864B7AD10>}
import ipdb; ipdb.set_trace()
