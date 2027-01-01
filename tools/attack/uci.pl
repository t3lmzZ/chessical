use IPC::Open2; use IO::Handle; use Time::HiRes qw(time sleep); $|=1;
my ($exe,$thr)=@ARGV; my $pid=open2(my $o,my $i,"./pin.exe","5",$exe); $i->autoflush(1);
sub s{print $i "$_[0]\n"} sub until_{my $re=shift;my @l;while(my $x=<$o>){$x=~s/\s+$//;push @l,$x;return @l if $x=~$re}print "ENGINE ENDED after: $last\n";exit 1}
&s("uci");until_(qr/^uciok/);&s("setoption name Threads value $thr");&s("setoption name Hash value 16");
&s("setoption name $_") for("Search value Strong","Safety Net value false","SafetyNet value false","Safety Net value off","unchecked value true","s_Smp value 1","t_asp value 0");
&s("isready");my @l=until_(qr/^readyok/);print "after options: ",join(" | ",grep{!/Hash/}@l),"\n";
my %p=(start=>"startpos",mated=>"fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",stale=>"fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",one=>"fen 7k/8/8/8/8/8/r7/K7 w - - 0 1",kk=>"fen 8/8/4k3/8/8/4K3/8/8 w - - 0 1",h99=>"fen 8/8/4k3/8/8/4K3/4Q3/8 w - - 99 80",h100=>"fen 8/8/4k3/8/8/4K3/4Q3/8 w - - 100 80",rep=>"startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8",mid=>"fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9",locked=>"fen 8/8/p1p1k1p1/P1P1p1P1/4P3/4K3/8/8 w - - 0 1",prom=>"fen 8/PPPk4/8/8/8/8/4Kppp/8 w - - 0 1",q3=>"fen QQQ5/8/8/3k4/8/8/8/K7 w - - 0 1");
my @go=("wtime 20 btime 20","wtime 20 btime 20 winc 10 binc 10","wtime 1 btime 1","wtime -50 btime -50","wtime 100 btime 100 movestogo 1","movetime 1","movetime 20","movetime 100","nodes 1","nodes 100","nodes 3000","depth 1","depth 4","depth 6","depth 30 movetime 50","depth 8 nodes 2000","depth 30 wtime 300 btime 300","mate 1","mate 3","mate 30 movetime 50","infinite","","depth 245 movetime 40");
my ($n,$late,$bad,$worst,$wstop)=(0,0,0,0,0);my %max;
for my $r(1..2){for my $k(sort keys %p){for my $g(@go){$last="$k go $g";&s("position $p{$k}");&s("isready");until_(qr/^readyok/);
 my $t=time;&s("go $g");my $lim=$g=~/time (-?\d+)/?$1:0;my $st=0;if($g eq "infinite"||$g eq ""||$g=~/^mate (30|3)/||$g=~/^depth (6|245)/){sleep 0.03;&s("isready");until_(qr/^readyok|^bestmove/)=~/x/;$st=time;&s("stop")}
 &s("isready") if 0; my @l;
 if($st){&s("isready");@l=until_(qr/^readyok/);my $d=1000*(time-$st);$wstop=$d if $d>$wstop;print "slow stop $d ms: $last\n" if $d>60;$n++;next}
 @l=until_(qr/^bestmove/);my $ms=1000*(time-$t);$n++;$max{$g}=$ms if $ms>($max{$g}//0);
 my($b)=$l[-1]=~/^bestmove (\S+)/;my($i)=grep{/^info depth/}reverse @l;
 if(!$i){print "no info line: $last -> $l[-1]\n" if $bad++<8}else{my($m)=$i=~/ pv ?(\S*)/;if($m ne $b&&!($m eq ""&&$b=~/0000|none/)){print "last line not bestmove: $last: $i / $b\n" if $bad++<8}my($v,$s)=$i=~/depth (\d+) seldepth (\d+)/;if(!defined $s||$s<$v){print "depths? $last: $i\n" if $bad++<8}
  if($g=~/nodes (\d+)$/&&$r==1){my($q)=$i=~/ nodes (\d+)/;$over{$1}=$q if $q>($over{$1}//0)}}
}}}
&s("position startpos");&s("go infinite");sleep 0.2;my $t=time;&s("quit");while(<$o>){}waitpid $pid,0;printf "threads $thr: %d searches, %d bad, slowest stop %.0f ms, quit %.0f ms, exit code %d\n",$n,$bad,$wstop,1000*(time-$t),$?>>8;
print join(", ",map{sprintf "%s: %.0f",$_||"(none)",$max{$_}}@go),"\nmost nodes: ",join(", ",map{"$_: $over{$_}"}sort{$a<=>$b}keys %over),"\n";
