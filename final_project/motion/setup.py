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
        ('share/' + package_name, ['motion/best.pt', 'motion/calibration.json']),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Karissa Barbu',
    maintainer_email='karissabarbu2027@u.northwestern.edu',
    description='Package that interfaces with ROS API for /move_group in MoveIt 2',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pour_node = motion.pour_node:main',
            # 'pick_node = motion.pick_node:main',
        ],
    },
)
