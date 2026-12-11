from setuptools import setup

setup(
    name='camera_calibration',
    version='0.1.0',
    packages=['camera_calibration'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/camera_calibration']),
        ('share/camera_calibration', ['package.xml']),
        ('share/camera_calibration/launch', ['launch/inspect.launch.xml']),
    ],
    install_requires=['setuptools'],
    maintainer='ME450 Group 1',
    maintainer_email='karissabarbu2027@u.northwestern.edu',
    description='Passive fixed RealSense color camera calibration with one AprilTag.',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': ['calibrate = camera_calibration.cli:main'],
    },
)
