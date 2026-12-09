from setuptools import find_packages, setup

package_name = 'orbbec_bev_odometry'


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='oit',
    maintainer_email='oit@todo.todo',
    description='Monocular SLAM (DA3 + floor range curve + SuperPoint/LightGlue PnP + appearance loop closure).',
    license='MIT',
    extras_require={
        'learned': [
            'numpy',
            'Pillow',
            'torch',
        ],
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'evaluate_learned_bev = orbbec_bev_odometry.evaluate_learned_bev:main',
        ],
    },
)
