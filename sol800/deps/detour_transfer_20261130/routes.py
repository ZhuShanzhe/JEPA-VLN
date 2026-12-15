"""Fixed exploration proposals shared by all scorers. A forward step is 0.25 m."""

def choices():
    result=[("straight", (1,)*8)]
    for side, turn, back in (("left",2,3),("right",3,2)):
        for k in (1,2,3):
            result.append((side+"_straight_"+str(k), (turn,)*k+(1,)*6))
            result.append((side+"_bend_"+str(k),(turn,)*k+(1,)*3+(back,)*k+(1,)*3))
    return result
