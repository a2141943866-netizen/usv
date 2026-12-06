import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'neupan_wamv'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml') + glob('config/*.xml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'models'), glob('models/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='lee',
    maintainer_email='a2141943866@gmail.com',
    description='NeuPAN 3-DOF MPC planner bridge for the WAM-V USV in Gazebo',
    license='GPL-3.0-only',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'neupan_node = neupan_wamv.neupan_node:main',
            'vision_detector = neupan_wamv.vision_detector_node:main',
            'thrust_guard = neupan_wamv.thrust_guard:main',
        ],
    },
)
