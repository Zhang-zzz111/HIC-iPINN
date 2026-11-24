import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.*;

/** Six transient checks initialized only from independently converged COMSOL steady solutions. */
public class SolveOwnInitialTransient {
 static final String ROOT="G:/Software/Pycharm/Project1/\u63d0\u4ea4\u7248\u7a0b\u5e8f/comsol\u6a21\u62df";
 static final String OUT=ROOT+"/independent_initial_20261111";
 static String meshSignature(Model m){return Arrays.deepToString(m.component("comp1").mesh("mesh1").getVertex())+Arrays.deepToString(m.component("comp1").mesh("mesh1").getElem("quad"));}
 static void writeTable(Model m,String tag,String filename,String[] header,double[][] values)throws Exception {
  m.result().table().create(tag,"Table");
  m.result().table(tag).setColumnHeaders(header);
  m.result().table(tag).setTableData(values);
  m.result().table(tag).save(OUT+"/"+filename);
 }
 static void runCase(String direction,double rate,double step,String suffix)throws Exception {
  String stem=direction+"_"+String.format(Locale.US,"%.1f",rate).replace('.','p')+suffix;
  Model m=ModelUtil.load("independent",OUT+"/COMSOL_"+direction+"_steady_solved.mph");
  if(Arrays.asList(m.component("comp1").func().tags()).contains("initInt"))throw new RuntimeException("Imported field still exists");
  String mesh0=meshSignature(m);
  double[][] xy=m.component("comp1").mesh("mesh1").getVertex();
  double[] steadyU=m.sol("sol1").getU();
  int day=(int)Math.floor(30/rate+1e-12);
  m.param().set("rate",String.format(Locale.US,"%.1f[m/d]",rate));
  m.param().set("duration",Integer.toString(day));
  m.param().set("R_penalty",direction.equals("rise")?"10[1/s]":"0.1[1/s]");
  m.param().set("wet_activation_tol",direction.equals("rise")?"1e-4[m]":"1e-8[m]");
  m.component("comp1").variable("var1").set("water_H","left_H0+direction_sign*rate*t");
  m.component("comp1").common().create("nodalMass","WeakContribution");
  m.component("comp1").common("nodalMass").selection().geom("geom1",2);
  m.component("comp1").common("nodalMass").selection().all();
  m.component("comp1").common("nodalMass").set("integrationOrder","2");
  String mass="";
  for(String uv:new String[]{"0,0","1,0","0,1","1,1"})mass+=(mass.isEmpty()?"":"+")+"atlocal("+uv+",d(rho_w*theta_gs,t))*test(atlocal("+uv+",p))/4";
  m.component("comp1").common("nodalMass").set("weakExpression","d(rho_w*theta_gs,t)*test(p)-("+mass+")");
  m.component("comp1").common("nodalMass").label("Same vertex-lumped storage as previous six-case check");
  m.component("comp1").common().create("nodalBoundary","WeakContribution");
  m.component("comp1").common("nodalBoundary").selection().named("selLeft");
  m.component("comp1").common("nodalBoundary").set("integrationOrder","2");
  String dry=direction.equals("rise")?"0[m]":"-max(dl.Hp,0[m])";
  String qin="R_penalty*if(y<=water_H+wet_activation_tol,water_H-y-dl.Hp,"+dry+")";
  String inflow="rho_w*("+qin+")";
  m.component("comp1").common("nodalBoundary").set("weakExpression","atlocal(0,"+inflow+")*test(atlocal(0,p))/2+atlocal(1,"+inflow+")*test(atlocal(1,p))/2");
  m.component("comp1").common("nodalBoundary").label("Moving reservoir: submerged head, exposed no-flow or one-way seepage");
  // Preserve a runnable steady study and disable the transient-only weak terms there.
  m.study("stdSteady").feature("stat").set("useadvanceddisable",true);
  m.study("stdSteady").feature("stat").set("disabledcommon",new String[]{"nodalMass","nodalBoundary"});
  m.study().create("stdTransient");
  m.study("stdTransient").label(stem+" transient from own COMSOL steady solution");
  m.study("stdTransient").create("time","Transient");
  m.study("stdTransient").feature("time").set("useadvanceddisable",true);
  m.study("stdTransient").feature("time").set("disabledphysics",new String[]{"dl/phLeftSteady"});
  m.study("stdTransient").feature("time").set("tunit","d");
  m.study("stdTransient").feature("time").set("tlist","range(0,1,duration)");
  m.study("stdTransient").feature("time").set("rtol","1e-5");
  m.study("stdTransient").createAutoSequences("sol");
  String sol="sol2";
  if(!Arrays.asList(m.sol().tags()).contains(sol))throw new RuntimeException("Missing transient solution");
  m.sol(sol).feature("v1").set("control","user");
  m.sol(sol).feature("v1").set("initmethod","sol");
  m.sol(sol).feature("v1").set("initsol","sol1");
  m.sol(sol).feature("v1").set("solnum","last");
  m.sol(sol).feature("t1").set("rtol","1e-5");
  m.sol(sol).feature("t1").set("maxorder",1);
  m.sol(sol).feature("t1").set("minorder",1);
  m.sol(sol).feature("t1").set("bdforder","1");
  m.sol(sol).feature("t1").set("tstepsbdf","strict");
  m.sol(sol).feature("t1").set("maxstepconstraintbdf","const");
  m.sol(sol).feature("t1").set("maxstepbdf",Double.toString(step)+"[d]");
  m.sol(sol).feature("t1").feature("fc1").set("maxiter",50);
  m.sol(sol).feature("t1").feature("fc1").set("dtech","auto");
  m.sol(sol).feature("t1").feature("fc1").set("jtech","onevery");
  m.label("COMSOL "+stem+" independent steady and transient");
  m.modelPath(OUT);
  m.save(OUT+"/COMSOL_"+stem+"_own_initial_unsolved.mph");
  System.out.println("TRANSIENT_START "+stem+" initial_solution=sol1 own_steady=true imported_field_function_absent=true");
  System.out.println("PHYSICAL_INPUTS "+stem+" left="+m.param().get("left_H0")+" right="+m.param().get("right_H")+" Ksat="+m.param().get("Ksat")+" theta_s="+m.param().get("theta_s")+" theta_r="+m.param().get("theta_r")+" A="+m.param().get("A_vg")+" n="+m.param().get("n_vg")+" K_file="+m.component("comp1").func("klogInt").getString("filename"));
  long started=System.nanoTime();
  m.sol(sol).runAll();
  if(!mesh0.equals(meshSignature(m)))throw new RuntimeException("Mesh changed");
  if(!Arrays.equals(steadyU,m.sol("sol1").getU()))throw new RuntimeException("Independent steady values modified");
  m.result().dataset().create("transientData","Solution");
  m.result().dataset("transientData").set("solution",sol);
  m.result().numerical().create("allNodes","Interp");
  m.result().numerical("allNodes").set("data","transientData");
  m.result().numerical("allNodes").set("expr",new String[]{"t/1[d]","dl.Hp","dl.Hp+y","withsol('sol1',dl.Hp)","dl.u/(1[m/s])*86400","dl.v/(1[m/s])*86400"});
  m.result().numerical("allNodes").setInterpolationCoordinates(xy);
  double[][][] data=m.result().numerical("allNodes").getData();
  int last=data[0].length-1;
  if(Math.abs(data[0][last][0]-day)>1e-8||Math.abs(data[0][0][0])>1e-10)throw new RuntimeException("Output time mismatch");
  String[] header=new String[]{"x_m","z_m","day","pressure_head_m","total_head_m","COMSOL_steady_initial_pressure_head_m","qx_m_d","qz_m_d"};
  for(int t:new int[]{0,last}) {
   double[][] rows=new double[6601][8];
   for(int n=0;n<6601;n++) {
    rows[n][0]=xy[0][n];rows[n][1]=xy[1][n];
    for(int e=0;e<6;e++){rows[n][e+2]=data[e][t][n];if(!Double.isFinite(data[e][t][n]))throw new RuntimeException("Nonfinite value");}
   }
   writeTable(m,t==0?"initialOutput":"finalOutput",stem+(t==0?"_day0.csv":"_final.csv"),header,rows);
  }
  double initialMax=0,initialMean=0;
  for(int n=0;n<6601;n++){double e=Math.abs(data[1][0][n]-data[3][0][n]);initialMax=Math.max(initialMax,e);initialMean+=e/6601;}
  double[][] left=new double[2][41];int ix=0;
  for(int n=0;n<6601;n++)if(Math.abs(xy[0][n])<1e-10){left[0][ix]=xy[0][n];left[1][ix++]=xy[1][n];}
  if(ix!=41)throw new RuntimeException("Left boundary node count");
  m.result().numerical().create("boundaryNodes","Interp");
  m.result().numerical("boundaryNodes").set("data","transientData");
  m.result().numerical("boundaryNodes").set("expr",new String[]{"t/1[d]","dl.Hp","dl.Hp+y","water_H","("+qin+")/(1[m/s])*86400"});
  m.result().numerical("boundaryNodes").setInterpolationCoordinates(left);
  double[][][] bd=m.result().numerical("boundaryNodes").getData();
  double[][] brows=new double[bd[0].length*41][7];int k=0;
  double wet=0,dryPos=0,dryIn=0;
  for(int t=0;t<bd[0].length;t++)for(int n=0;n<41;n++){
   brows[k][0]=left[0][n];brows[k][1]=left[1][n];for(int e=0;e<5;e++)brows[k][e+2]=bd[e][t][n];k++;
   if(bd[0][t][n]>0){
    if(left[1][n]<=bd[3][t][n]+1e-8)wet=Math.max(wet,Math.abs(bd[2][t][n]-bd[3][t][n]));
    else {dryPos=Math.max(dryPos,bd[1][t][n]);dryIn=Math.max(dryIn,bd[4][t][n]);}
   }
  }
  writeTable(m,"boundaryOutput",stem+"_boundary_all_days.csv",new String[]{"x_m","z_m","day","pressure_head_m","total_head_m","reservoir_head_m","prescribed_inward_flux_m_d"},brows);
  writeTable(m,"auditOutput",stem+"_audit.csv",new String[]{"nodes","quads","output_times","initial_mean_adjustment_m","initial_max_adjustment_m","wet_head_max_error_after_day0_m","dry_positive_head_max_after_day0_m","dry_inward_flux_max_after_day0_m_d"},new double[][]{{6601,6400,bd[0].length,initialMean,initialMax,wet,dryPos,dryIn}});
  m.save(OUT+"/COMSOL_"+stem+"_own_initial_solved.mph");
  if(wet>5e-4||dryPos>5e-4||dryIn>1e-12)throw new RuntimeException("Boundary audit failed "+stem+" wet="+wet+" dry_positive="+dryPos+" dry_inflow="+dryIn);
  System.out.println("TRANSIENT_OK "+stem+" seconds="+(System.nanoTime()-started)/1e9+" day="+day+" initial_MAE_adjustment_m="+initialMean+" wet_error_m="+wet+" mesh_and_steady_solution_unchanged=true");
  ModelUtil.remove(m.tag());
 }
 public static Model run()throws Exception {
  for(String direction:new String[]{"rise","fall"})for(double rate:new double[]{0.8,2.7,4.7})runCase(direction,rate,0.05,"");
  return ModelUtil.create("TransientCompleted");
 }
 public static void main(String[] args)throws Exception{run();}
}
