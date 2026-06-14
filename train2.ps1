$dataset = "bitcoin"
$gpu = 1
$target = 0
$p = 0.8
$frac = 0.1

Write-Host $dataset
Write-Host $frac
Write-Host $p

ForEach ($triggersize in 3) {
    Write-Host $triggersize
    python main2.py --device $gpu --dataset $dataset --target $target --seed 7 --fold_idx 0  --frac $frac --prob $p --triggersize $triggersize --K 2 --degree_as_tag --filenamebd myresults/$($dataset)_$($graphtype)_prob_$p_frac_$frac_trig_$triggersize
}

