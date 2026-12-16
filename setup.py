# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE

"""Build configuration for optional C99 protobuf wire accelerator."""

import os
import sys

from setuptools import Extension, setup

extra_compile_args: list[str] = []
extra_link_args: list[str] = []
libraries: list[str] = []
if sys.platform != 'win32':
  repo_root = os.path.dirname(os.path.abspath(__file__))
  extra_compile_args = [
      '-O3',
      '-DNDEBUG',
      '-fno-ident',
      '-fvisibility=hidden',
      f'-ffile-prefix-map={repo_root}=.',
  ]
  libraries = ['m']
  if sys.platform.startswith('linux'):
    extra_link_args = ['-Wl,-s']

setup(
    ext_modules=[
        Extension(
            'waymax.dataloader._proto_wire_c',
            sources=['src/waymax/dataloader/_proto_wire_c.c'],
            optional=True,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ]
)
