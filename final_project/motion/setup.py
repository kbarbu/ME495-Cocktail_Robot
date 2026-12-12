from glob import glob

from setuptools import find_packages, setup

package_name = 'motion'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.xml')),
    ],
    package_data={'': ['py.typed'],
                  package_name: ['models/*']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Karissa Barbu',
    maintainer_email='karissabarbu2027@u.northwestern.edu',
    description='Package that enables a robot to make a drink using a camera with YOLO',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pour_node = motion.pour_node:main',
        ],
    },
)
