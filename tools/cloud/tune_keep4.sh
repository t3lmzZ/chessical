#!/bin/bash
# selfplay53, 8 king areas; the games of the tuning are kept
a=("$@"); a[4]=../d/data/t12.gam
exec ../d/selfplay53_a8 "${a[@]}"
